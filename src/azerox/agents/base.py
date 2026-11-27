"""Base agent execution loop with tool calling, timeouts, and token accounting."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from azerox.config.models import AgentRole
from azerox.providers.base import ChatMessage, ProviderError, TokenUsage, ToolDefinition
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


class BaseAgent:
    """Autonomous specialized agent backed by a routed LLM and structured Toolbox."""

    role: AgentRole = AgentRole.ENGINEER
    system_prompt: str = "You are a helpful software engineering agent."
    allow_tools: bool = True

    def __init__(
        self,
        router: ModelRouter,
        toolbox: Toolbox,
        max_iterations: int = 16,
        timeout_seconds: int = 120,
        temperature: float = 0.2,
        max_tokens: int = 4096,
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

        tools: list[ToolDefinition] | None = self.toolbox.definitions() if self.allow_tools else None
        total_usage = TokenUsage()
        tool_count = 0

        async def _loop() -> AgentResult:
            nonlocal tool_count, provider, model
            tried: set[tuple[str, str]] = set()
            for _ in range(self.max_iterations):
                while True:
                    tried.add((provider.name, model))
                    try:
                        resp = await provider.generate(
                            messages,
                            model,
                            tools=tools,
                            temperature=self.temperature,
                            max_tokens=self.max_tokens,
                        )
                        break
                    except ProviderError as exc:
                        switched = False
                        if provider.name == "gemini" and ("gemini-2.5-flash" != model) and (provider.name, "gemini-2.5-flash") not in tried:
                            model = "gemini-2.5-flash"
                            switched = True
                        if not switched:
                            candidates = list(self.router.configured_cloud_providers())
                            if self.router.config.fallback_provider and self.router.config.fallback_provider not in candidates:
                                candidates.append(self.router.config.fallback_provider)
                            for alt_name in candidates:
                                alt_prov = self.router.registry.get(alt_name)
                                alt_model = self.router._default_model_for(alt_name)
                                if alt_prov is not None and (alt_name, alt_model) not in tried:
                                    provider = alt_prov
                                    model = alt_model
                                    switched = True
                                    break
                        if not switched:
                            raise
                        if on_activity:
                            on_activity(self.role.value.upper(), f"Provider error ({exc}), switching to {provider.name}/{model}")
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
                    return AgentResult(
                        role=self.role.value,
                        success=True,
                        output=resp.content,
                        provider=provider.name,
                        model=model,
                        usage=total_usage,
                        tool_calls_count=tool_count,
                    )

                messages.append(ChatMessage(role="assistant", content=resp.content, tool_calls=calls))
                for tc in calls:
                    tool_count += 1
                    if on_activity:
                        on_activity(self.role.value.upper(), f"Tool {tc.name}({tc.arguments})")
                    res = await self.toolbox.execute(tc.name, tc.arguments, agent_name=self.role.value)
                    tool_text = (
                        res.output
                        if res.ok
                        else f"ERROR: {res.error}\nAdjust your approach or inspect the target before retrying."
                    )
                    messages.append(
                        ChatMessage(role="tool", content=tool_text[:8000], tool_call_id=tc.id, name=tc.name)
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
                    messages,
                    model,
                    tools=None,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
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
