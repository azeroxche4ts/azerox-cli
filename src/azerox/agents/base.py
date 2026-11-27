"""Base agent execution loop with tool calling, timeouts, and token accounting."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from azerox.config.models import AgentRole
from azerox.providers.base import ChatMessage, ProviderRateLimitError, TokenUsage, ToolDefinition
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
        max_iterations: int = 6,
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
            for _ in range(self.max_iterations):
                try:
                    resp = await provider.generate(
                        messages,
                        model,
                        tools=tools,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                    )
                except ProviderRateLimitError:
                    switched = False
                    for alt_name in self.router.configured_cloud_providers():
                        if alt_name != provider.name:
                            alt_prov = self.router.registry.get(alt_name)
                            if alt_prov is not None:
                                provider = alt_prov
                                model = self.router._default_model_for(alt_name)
                                switched = True
                                break
                    if not switched and provider.name == "gemini" and model != "gemini-2.5-flash":
                        model = "gemini-2.5-flash"
                        switched = True
                    if not switched:
                        raise
                    if on_activity:
                        on_activity(self.role.value.upper(), f"Rate limited (429), switching to {provider.name}/{model}")
                    resp = await provider.generate(
                        messages,
                        model,
                        tools=tools,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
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
                    tool_text = res.output if res.ok else f"ERROR: {res.error}"
                    messages.append(
                        ChatMessage(role="tool", content=tool_text[:8000], tool_call_id=tc.id, name=tc.name)
                    )

            return AgentResult(
                role=self.role.value,
                success=True,
                output="Reached max tool iterations; returning latest state.",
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
