"""Anthropic Claude provider adapter."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from azerox.providers.base import (
    BaseProvider,
    ChatMessage,
    ModelCapabilities,
    ModelInfo,
    ProviderAuthError,
    ProviderCategory,
    ProviderHealth,
    ProviderResponse,
    StreamEvent,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    estimate_cost,
)

ANTHROPIC_MODELS = [
    ModelInfo(
        id="claude-3-5-sonnet-latest",
        provider="anthropic",
        capabilities=ModelCapabilities(tools=True, vision=True, reasoning=True, context_window=200_000),
        input_cost_per_1m=3.0,
        output_cost_per_1m=15.0,
    ),
    ModelInfo(
        id="claude-3-5-haiku-latest",
        provider="anthropic",
        capabilities=ModelCapabilities(tools=True, vision=True, reasoning=False, context_window=200_000),
        input_cost_per_1m=0.8,
        output_cost_per_1m=4.0,
    ),
]


class AnthropicProvider(BaseProvider):
    """Adapter for Anthropic Messages API (`/v1/messages`)."""

    name = "anthropic"
    is_local = False
    category = ProviderCategory.API_CLOUD

    def __init__(
        self,
        base_url: str = "https://api.anthropic.com",
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(base_url, api_key, timeout_seconds, max_retries, transport)

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ProviderAuthError(self.name, "Missing API key for anthropic. Use /keys add anthropic.")
        return {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

    async def list_models(self) -> list[ModelInfo]:
        if not self.api_key:
            raise ProviderAuthError(self.name, "Missing API key for anthropic. Use /keys add anthropic.")
        try:
            resp = await self._request_with_retry("GET", "/v1/models", headers=self._headers())
            data = resp.json()
            models = [
                ModelInfo(
                    id=item["id"],
                    provider=self.name,
                    capabilities=ModelCapabilities(tools=True, vision=True, reasoning=True, context_window=200_000),
                )
                for item in data.get("data", [])
                if item.get("id")
            ]
            return models or list(ANTHROPIC_MODELS)
        except Exception:
            return list(ANTHROPIC_MODELS)

    @staticmethod
    def _split_messages(messages: list[ChatMessage]) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        convo: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            elif msg.role == "tool":
                convo.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id or "tool_0",
                                "content": msg.content,
                            }
                        ],
                    }
                )
            else:
                convo.append({"role": msg.role, "content": msg.content})
        return "\n\n".join(system_parts), convo

    async def generate(
        self,
        messages: list[ChatMessage],
        model: str,
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        system_prompt, convo = self._split_messages(messages)
        payload: dict[str, Any] = {
            "model": model,
            "messages": convo,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if tools:
            payload["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]

        resp = await self._request_with_retry("POST", "/v1/messages", headers=self._headers(), json_body=payload)
        data = resp.json()
        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                texts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.get("id", ""),
                        name=block.get("name", ""),
                        arguments=block.get("input", {}),
                    )
                )
        usage_raw = data.get("usage") or {}
        pt = int(usage_raw.get("input_tokens") or 0)
        ct = int(usage_raw.get("output_tokens") or 0)
        return ProviderResponse(
            content="\n".join(texts),
            model=data.get("model", model),
            provider=self.name,
            tool_calls=tool_calls,
            usage=TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct, cost_usd=estimate_cost(model, pt, ct)),
            finish_reason=data.get("stop_reason") or "stop",
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str,
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AsyncIterator[StreamEvent]:
        system_prompt, convo = self._split_messages(messages)
        payload: dict[str, Any] = {
            "model": model,
            "messages": convo,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if system_prompt:
            payload["system"] = system_prompt
        try:
            async with self._client() as client:
                async with client.stream("POST", "/v1/messages", headers=self._headers(), json=payload) as resp:
                    if resp.status_code >= 400:
                        await resp.aread()
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        chunk = json.loads(line[6:])
                        if chunk.get("type") == "content_block_delta":
                            delta = chunk.get("delta", {})
                            if delta.get("type") == "text_delta":
                                yield StreamEvent(delta_text=delta.get("text", ""))
                        elif chunk.get("type") == "message_stop":
                            yield StreamEvent(done=True)
        except Exception as exc:
            raise self._normalize_http_error(exc) from exc

    async def health_check(self) -> ProviderHealth:
        start = time.monotonic()
        try:
            if not self.api_key:
                raise ProviderAuthError(self.name, "API key not configured")
            resp = await self._request_with_retry("GET", "/v1/models", headers=self._headers())
            data = resp.json()
            latency = round((time.monotonic() - start) * 1000, 1)
            count = len(data.get("data", []))
            return ProviderHealth(
                provider=self.name,
                healthy=True,
                latency_ms=latency,
                message=f"Connected ({count} models)",
                models_count=count,
            )
        except Exception as exc:
            err = self._normalize_http_error(exc)
            return ProviderHealth(provider=self.name, healthy=False, message=str(err))
