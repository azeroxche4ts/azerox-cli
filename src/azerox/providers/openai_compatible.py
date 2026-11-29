"""OpenAI, OpenRouter, and OpenAI-compatible provider adapters."""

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


class OpenAICompatibleProvider(BaseProvider):
    """Adapter for OpenAI, OpenRouter, and OpenAI-compatible `/v1` APIs."""

    name = "openai_compatible"
    is_local = False

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        provider_name: str = "openai",
        extra_headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(base_url, api_key, timeout_seconds, max_retries, transport)
        self.name = provider_name
        self.category = (
            ProviderCategory.API_CLOUD
            if provider_name in ("openai", "openrouter")
            else ProviderCategory.OTHER_PROVIDER
        )
        self.extra_headers = extra_headers or {}

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _require_key_if_cloud(self) -> None:
        if self.name in ("openai", "openrouter") and not self.api_key:
            raise ProviderAuthError(self.name, f"Missing API key for {self.name}. Use /keys add {self.name}.")

    def _infer_capabilities(self, model_id: str) -> ModelCapabilities:
        lower = model_id.lower()
        return ModelCapabilities(
            tools=True,
            vision="4o" in lower or "vision" in lower or "claude-3" in lower or "gemini" in lower,
            reasoning=lower.startswith(("o1", "o3", "o4")) or "r1" in lower,
            streaming=True,
            context_window=128_000 if "gpt-4" in lower or "claude" in lower else 32_768,
        )

    async def list_models(self) -> list[ModelInfo]:
        self._require_key_if_cloud()
        resp = await self._request_with_retry("GET", "/models", headers=self._headers())
        data = resp.json()
        models: list[ModelInfo] = []
        skip_tokens = (
            "tts-",
            "whisper",
            "dall-e",
            "gpt-image",
            "gpt-audio",
            "realtime",
            "transcribe",
            "embedding",
            "moderation",
            "babbage",
            "davinci",
            ":batch",
            "prompt-guard",
            "safeguard",
            "orpheus",
            "guard-",
        )
        for item in data.get("data", []):
            mid = item.get("id", "")
            if not mid:
                continue
            low = mid.lower()
            if any(tok in low for tok in skip_tokens):
                continue
            models.append(
                ModelInfo(
                    id=mid,
                    provider=self.name,
                    capabilities=self._infer_capabilities(mid),
                )
            )
        if self.name == "openrouter":
            if not any(m.id == "openrouter/auto" for m in models):
                models.insert(
                    0,
                    ModelInfo(
                        id="openrouter/auto",
                        provider=self.name,
                        capabilities=self._infer_capabilities("openrouter/auto"),
                    ),
                )
            models.sort(
                key=lambda m: (
                    0 if m.id == "openrouter/auto" else (1 if m.id.endswith(":free") else 2),
                    m.id,
                )
            )
        elif self.name == "openai":
            preferred = ("gpt-4o-mini", "gpt-4o", "gpt-4.1", "gpt-5", "o3", "o4")
            models.sort(key=lambda m: (0 if m.id.startswith(preferred) else 1, m.id))
        elif self.name == "groq":
            preferred = ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/", "llama-3")
            models.sort(key=lambda m: (0 if m.id.startswith(preferred) else 1, m.id))
        return models

    @staticmethod
    def _format_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in msg.tool_calls
                ]
            out.append(entry)
        return out

    @staticmethod
    def _format_tools(tools: list[ToolDefinition] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    @staticmethod
    def _parse_tool_calls(raw: list[dict[str, Any]] | None) -> list[ToolCall]:
        parsed: list[ToolCall] = []
        for idx, tc in enumerate(raw or []):
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args else {}
                except json.JSONDecodeError:
                    args = {"raw": raw_args}
            else:
                args = raw_args if isinstance(raw_args, dict) else {}
            parsed.append(ToolCall(id=tc.get("id", f"tc_{idx}"), name=fn.get("name", ""), arguments=args))
        return parsed

    async def generate(
        self,
        messages: list[ChatMessage],
        model: str,
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        self._require_key_if_cloud()
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._format_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        formatted_tools = self._format_tools(tools)
        if formatted_tools:
            payload["tools"] = formatted_tools

        resp = await self._request_with_retry("POST", "/chat/completions", headers=self._headers(), json_body=payload)
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {})
        usage_raw = data.get("usage") or {}
        pt = int(usage_raw.get("prompt_tokens") or 0)
        ct = int(usage_raw.get("completion_tokens") or 0)
        return ProviderResponse(
            content=msg.get("content") or "",
            model=data.get("model", model),
            provider=self.name,
            tool_calls=self._parse_tool_calls(msg.get("tool_calls")),
            usage=TokenUsage(
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=int(usage_raw.get("total_tokens") or (pt + ct)),
                cost_usd=estimate_cost(model, pt, ct),
            ),
            finish_reason=choice.get("finish_reason") or "stop",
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
        self._require_key_if_cloud()
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._format_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        formatted_tools = self._format_tools(tools)
        if formatted_tools:
            payload["tools"] = formatted_tools

        try:
            async with self._client() as client:
                async with client.stream("POST", "/chat/completions", headers=self._headers(), json=payload) as resp:
                    if resp.status_code >= 400:
                        await resp.aread()
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        raw = line[6:].strip()
                        if raw == "[DONE]":
                            yield StreamEvent(done=True)
                            break
                        chunk = json.loads(raw)
                        choice = (chunk.get("choices") or [{}])[0]
                        delta = choice.get("delta", {})
                        yield StreamEvent(
                            delta_text=delta.get("content") or "",
                            done=choice.get("finish_reason") is not None,
                        )
        except Exception as exc:
            raise self._normalize_http_error(exc) from exc

    async def health_check(self) -> ProviderHealth:
        start = time.monotonic()
        try:
            models = await self.list_models()
            latency = round((time.monotonic() - start) * 1000, 1)
            return ProviderHealth(
                provider=self.name,
                healthy=True,
                latency_ms=latency,
                message=f"Connected ({len(models)} models available)",
                models_count=len(models),
            )
        except Exception as exc:
            err = self._normalize_http_error(exc)
            return ProviderHealth(provider=self.name, healthy=False, message=str(err))
