"""Base agent execution loop with tool calling, timeouts, and token accounting."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from azerox.config.models import AgentRole
from azerox.providers.base import (
    ChatMessage,
    ProviderAuthError,
    ProviderError,
    ProviderResponse,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from azerox.routing.policies import RoutingRequest
from azerox.routing.router import ModelRouter
from azerox.tools.toolbox import Toolbox

ActivityCallback = Callable[[str, str], None]


@dataclass
class AgentResult:
    """Structured output returned by an agent execution."""

    role: str
    success: bool
    output: str
    provider: str
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    tool_calls_count: int = 0


_JSON_TOOL_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>.*?(?:</tool_call>|$)", re.DOTALL | re.IGNORECASE)
_PRE_ACTION_NARRATION_RE = re.compile(
    r"(?:let(?:'s| me)\s+(?:start\s+by\s+|now\s+)?(?:writ(?:e|ing)|creat(?:e|ing)|build(?:ing)?|generat(?:e|ing))|"
    r"i(?:'ll| will)(?:\s+now)?\s+(?:build|create|write|start|focus\s+on\s+creating)|"
    r"now\s+i(?:'ll| will)\s+(?:write|create|build))\b",
    re.IGNORECASE,
)


def _truncate_tool_output(text: str, limit: int = 2000) -> str:
    """Keep head and tail of long tool output to preserve errors while bounding tokens."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head - 24
    return f"{text[:head]}\n...[truncated {len(text) - limit} chars]...\n{text[-tail:]}"


def _compact_history_messages(messages: list[ChatMessage], keep_recent_tools: int = 2) -> list[ChatMessage]:
    """Compact older tool-result messages so multi-iteration prompts stay small and fast."""
    tool_indices = [i for i, m in enumerate(messages) if m.role == "tool"]
    if len(tool_indices) <= keep_recent_tools:
        return messages
    cutoff = tool_indices[-keep_recent_tools]
    compacted: list[ChatMessage] = []
    for i, msg in enumerate(messages):
        if i < cutoff and msg.role == "tool" and len(msg.content) > 320:
            compacted.append(
                ChatMessage(
                    role="tool",
                    content=f"{msg.content[:280]}\n...[compacted]",
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                )
            )
        else:
            compacted.append(msg)
    return compacted


class BaseAgent:
    """Autonomous specialized agent backed by a routed LLM and structured Toolbox."""

    role: AgentRole = AgentRole.ENGINEER
    system_prompt: str = "You are a helpful software engineering agent."
    allow_tools: bool = True
    allowed_tools: frozenset[str] | None = None

    def __init__(
        self,
        router: ModelRouter,
        toolbox: Toolbox,
        max_iterations: int = 8,
        timeout_seconds: int = 600,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> None:
        self.router = router
        self.toolbox = toolbox
        self.max_iterations = max_iterations
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def run(
        self,
        prompt: str,
        *,
        context: str = "",
        on_activity: ActivityCallback | None = None,
        on_stream: Callable[[str], None] | None = None,
    ) -> AgentResult:
        provider, model, _ = self.router.get_provider_and_model(
            RoutingRequest(role=self.role, require_tools=self.allow_tools)
        )
        if on_activity:
            on_activity(self.role.value.upper(), f"Running on {provider.name}/{model}")

        messages: list[ChatMessage] = [ChatMessage(role="system", content=self.system_prompt)]
        user_body = f"{context}\n\nTask:\n{prompt}".strip() if context else prompt
        messages.append(ChatMessage(role="user", content=user_body))

        tools: list[ToolDefinition] | None = None
        if self.allow_tools:
            all_tools = self.toolbox.definitions()
            tools = (
                [t for t in all_tools if t.name in self.allowed_tools]
                if self.allowed_tools is not None
                else all_tools
            )
        total_usage = TokenUsage()
        tool_count = 0
        completed_actions: list[str] = []
        tool_summaries: list[str] = []

        per_call_timeout = min(45.0, max(0.2, self.timeout_seconds * 0.25))
        async def _loop() -> AgentResult:
            nonlocal tool_count, provider, model
            tried: set[tuple[str, str]] = set()
            if self.allow_tools:
                max_iters = max(self.max_iterations, 14) if self.role in (AgentRole.ENGINEER, AgentRole.DEBUGGER, AgentRole.TESTER) else self.max_iterations
            else:
                max_iters = 1
            for it_idx in range(max_iters):
                if (
                    self.allow_tools
                    and self.role in (AgentRole.ENGINEER, AgentRole.DEBUGGER)
                    and it_idx == max_iters - 2
                    and not completed_actions
                ):
                    messages.append(
                        ChatMessage(
                            role="user",
                            content="STOP reading/searching. Call write_file or edit_file NOW to implement the requested changes.",
                        )
                    )
                if self.allow_tools and it_idx == max_iters - 1:
                    messages.append(
                        ChatMessage(
                            role="user",
                            content=(
                                "You are on your final tool iteration. Do not run exploratory list/search commands; "
                                "execute your write_file/edit_file or final verification check NOW."
                            ),
                        )
                    )
                while True:
                    tried.add((provider.name, model))
                    try:
                        compact_msgs = _compact_history_messages(messages)
                        if on_stream is not None and not tools:
                            text_parts: list[str] = []
                            stream_calls: list[ToolCall] = []
                            stream_usage = TokenUsage()

                            async def _consume_stream() -> ProviderResponse:
                                nonlocal stream_usage
                                async for ev in provider.stream(
                                    compact_msgs,
                                    model,
                                    tools=tools,
                                    temperature=self.temperature,
                                    max_tokens=self.max_tokens,
                                ):
                                    if ev.delta_text:
                                        text_parts.append(ev.delta_text)
                                        on_stream(ev.delta_text)
                                    if ev.tool_calls:
                                        stream_calls.extend(ev.tool_calls)
                                    if ev.usage is not None:
                                        stream_usage = ev.usage
                                return ProviderResponse(
                                    content="".join(text_parts),
                                    model=model,
                                    provider=provider.name,
                                    tool_calls=stream_calls,
                                    usage=stream_usage,
                                )

                            resp = await asyncio.wait_for(_consume_stream(), timeout=per_call_timeout)
                        else:
                            resp = await asyncio.wait_for(
                                provider.generate(
                                    compact_msgs,
                                    model,
                                    tools=tools,
                                    temperature=self.temperature,
                                    max_tokens=self.max_tokens,
                                ),
                                timeout=per_call_timeout,
                            )
                        break
                    except Exception as exc:
                        if isinstance(exc, asyncio.CancelledError):
                            raise
                        if isinstance(exc, asyncio.TimeoutError):
                            exc = ProviderTimeoutError(
                                provider.name,
                                f"Request timed out after {int(per_call_timeout)}s",
                            )
                        if (
                            self.router.config.default_provider.lower() != "auto"
                            and self.router.config.default_model.lower() != "auto"
                        ):
                            raise exc
                        nxt = await self.router.next_fallback_async(
                            self.role,
                            tried,
                            current_provider=provider.name,
                            current_model=model,
                            skip_same_provider=isinstance(exc, (ProviderAuthError, ProviderUnavailableError)),
                        )
                        if nxt is None:
                            raise exc
                        provider, model = nxt
                        if on_activity:
                            err_note = (str(exc).splitlines() or [type(exc).__name__])[0][:80]
                            on_activity(
                                self.role.value.upper(),
                                f"Attempt failed ({err_note}); switching to {provider.name}/{model}",
                            )
                total_usage.prompt_tokens += resp.usage.prompt_tokens
                total_usage.completion_tokens += resp.usage.completion_tokens
                total_usage.total_tokens += resp.usage.total_tokens
                total_usage.cost_usd = round(total_usage.cost_usd + resp.usage.cost_usd, 6)

                calls = resp.tool_calls
                if not calls and self.allow_tools:
                    # Fallback for models without native tool-calling support
                    m = _JSON_TOOL_RE.search(resp.content)
                    if m:
                        try:
                            parsed = json.loads(m.group(1))
                            if isinstance(parsed, dict) and "tool" in parsed:
                                from azerox.providers.base import ToolCall

                                calls = [
                                    ToolCall(
                                        id="json_fallback_0",
                                        name=str(parsed["tool"]),
                                        arguments=parsed.get("arguments", {}),
                                    )
                                ]
                        except json.JSONDecodeError:
                            pass

                if not calls:
                    cleaned_out = _TOOL_CALL_TAG_RE.sub("", _THINK_TAG_RE.sub("", resp.content)).strip()
                    looks_like_unexecuted_draft = (
                        resp.finish_reason == "length"
                        or _PRE_ACTION_NARRATION_RE.search(cleaned_out) is not None
                        or "<!DOCTYPE" in cleaned_out
                        or "```html" in cleaned_out
                    )
                    if (
                        self.allow_tools
                        and self.role in (AgentRole.ENGINEER, AgentRole.DESIGN, AgentRole.TESTER, AgentRole.DEBUGGER)
                        and tool_count == 0
                        and it_idx < 2
                        and looks_like_unexecuted_draft
                    ):
                        messages.append(
                            ChatMessage(
                                role="user",
                                content="Do NOT write essays or paste code in chat—call write_file, edit_file, or run_command NOW.",
                            )
                        )
                        continue
                    if (
                        self.allow_tools
                        and self.role in (AgentRole.ENGINEER, AgentRole.DESIGN)
                        and tool_count == 0
                        and resp.finish_reason == "length"
                    ):
                        return AgentResult(
                            role=self.role.value,
                            success=False,
                            output="Response truncated before any file tool (write_file/edit_file) was called.",
                            provider=provider.name,
                            model=model,
                            usage=total_usage,
                            tool_calls_count=0,
                        )
                    if completed_actions and (
                        not cleaned_out
                        or _PRE_ACTION_NARRATION_RE.search(cleaned_out)
                    ):
                        actions_block = "\n".join(f"- {act}" for act in completed_actions)
                        cleaned_out = f"Completed:\n{actions_block}"
                    elif not cleaned_out and tool_count > 0:
                        messages.append(
                            ChatMessage(
                                role="user",
                                content="Provide a concise summary of your findings and verification results based on the tool outputs above.",
                            )
                        )
                        try:
                            sum_resp = await asyncio.wait_for(
                                provider.generate(
                                    _compact_history_messages(messages),
                                    model,
                                    tools=None,
                                    temperature=self.temperature,
                                    max_tokens=min(self.max_tokens, 1024),
                                ),
                                timeout=per_call_timeout,
                            )
                            total_usage.prompt_tokens += sum_resp.usage.prompt_tokens
                            total_usage.completion_tokens += sum_resp.usage.completion_tokens
                            total_usage.total_tokens += sum_resp.usage.total_tokens
                            total_usage.cost_usd = round(total_usage.cost_usd + sum_resp.usage.cost_usd, 6)
                            cleaned_out = _THINK_TAG_RE.sub("", sum_resp.content).strip()
                        except Exception:
                            cleaned_out = ""
                        if not cleaned_out and tool_summaries:
                            cleaned_out = "Observed:\n" + "\n".join(f"- {s}" for s in tool_summaries[-8:])
                    return AgentResult(
                        role=self.role.value,
                        success=True,
                        output=cleaned_out,
                        provider=provider.name,
                        model=model,
                        usage=total_usage,
                        tool_calls_count=tool_count,
                    )

                messages.append(ChatMessage(role="assistant", content=resp.content, tool_calls=calls))
                for tc in calls:
                    tool_count += 1
                    if on_activity:
                        on_activity(self.role.value.upper(), f"Using {tc.name}")
                    res = await self.toolbox.execute(tc.name, tc.arguments, agent_name=self.role.value)
                    raw_summary = (res.output or res.error) if res.ok else (res.error or res.output)
                    first_line = (raw_summary.splitlines() or ["ok"])[0][:120]
                    tool_summaries.append(f"{tc.name}: {first_line}")
                    if res.ok and tc.name in ("write_file", "edit_file", "write_artifact", "git_commit") and res.output.strip():
                        completed_actions.append(res.output.splitlines()[0])
                    err_body = res.error or res.output or "Unknown tool error"
                    tool_text = (
                        res.output
                        if res.ok
                        else f"ERROR: {err_body}\nAdjust your approach or inspect the target before retrying."
                    )
                    messages.append(
                        ChatMessage(
                            role="tool",
                            content=_truncate_tool_output(tool_text, limit=2000),
                            tool_call_id=tc.id,
                            name=tc.name,
                        )
                    )

            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "You have reached the tool iteration limit. Without calling any more tools, "
                        "summarize what you observed, what changes you made, what checks passed or failed, "
                        "and any remaining steps."
                    ),
                )
            )
            try:
                final_resp = await provider.generate(
                    _compact_history_messages(messages),
                    model,
                    tools=None,
                    temperature=self.temperature,
                    max_tokens=min(self.max_tokens, 1024),
                )
                total_usage.prompt_tokens += final_resp.usage.prompt_tokens
                total_usage.completion_tokens += final_resp.usage.completion_tokens
                total_usage.total_tokens += final_resp.usage.total_tokens
                total_usage.cost_usd = round(total_usage.cost_usd + final_resp.usage.cost_usd, 6)
                final_text = final_resp.content
            except Exception:
                final_text = "Reached max tool iterations; returning latest state."

            return AgentResult(
                role=self.role.value,
                success=True,
                output=final_text,
                provider=provider.name,
                model=model,
                usage=total_usage,
                tool_calls_count=tool_count,
            )

        try:
            return await asyncio.wait_for(_loop(), timeout=self.timeout_seconds)
        except ProviderTimeoutError as exc:
            return AgentResult(
                role=self.role.value,
                success=False,
                output=str(exc),
                provider=provider.name,
                model=model,
                usage=total_usage,
                tool_calls_count=tool_count,
            )
        except asyncio.TimeoutError:
            return AgentResult(
                role=self.role.value,
                success=False,
                output=f"Agent timed out after {self.timeout_seconds}s.",
                provider=provider.name,
                model=model,
                usage=total_usage,
                tool_calls_count=tool_count,
            )
