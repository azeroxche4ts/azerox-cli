"""Google Gemini provider adapter."""

from __future__ import annotations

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


class GeminiProvider(BaseProvider):
    """Adapter for Google Gemini REST API (`/v1beta`)."""

    name = "gemini"
    is_local = False
    category = ProviderCategory.API_CLOUD

    def __init__(
        self,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(base_url, api_key, timeout_seconds, max_retries, transport)

    def _require_key(self) -> str:
        if not self.api_key:
            raise ProviderAuthError(self.name, "Missing API key for gemini. Use /keys add gemini.")
        return self.api_key

    async def list_models(self) -> list[ModelInfo]:
        key = self._require_key()
        resp = await self._request_with_retry("GET", "/models", params={"key": key})
        data = resp.json()
        models: list[ModelInfo] = []
        skip_tokens = ("tts", "embedding", "imagen", "image", "veo", "aqa", "robotics", "lyria")
        for item in data.get("models", []):
            raw_name = item.get("name", "")
            mid = raw_name.removeprefix("models/")
            if not mid:
                continue
            methods = item.get("supportedGenerationMethods")
            if isinstance(methods, list) and "generateContent" not in methods:
                continue
            low = mid.lower()
            if any(tok in low for tok in skip_tokens):
                continue
            models.append(
                ModelInfo(
                    id=mid,
                    provider=self.name,
                    capabilities=ModelCapabilities(
                        tools=True,
                        vision=True,
                        reasoning="pro" in low or "2.5" in low,
                        context_window=int(item.get("inputTokenLimit") or 128_000),
                    ),
                    description=item.get("displayName", ""),
                )
            )
        preferred = ("gemini-2.5-flash", "gemini-flash-latest", "gemini-2.5-flash-lite", "gemini-flash-lite-latest", "gemma-")
        models.sort(key=lambda m: (0 if m.id.startswith(preferred) else 1, m.id))
        return models

    @staticmethod
    def _build_payload(
        messages: list[ChatMessage],
        tools: list[ToolDefinition] | None,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        sys_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                sys_parts.append(msg.content)
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
                if not parts:
                    parts.append({"text": " "})
                contents.append({"role": "model", "parts": parts})
            elif msg.role == "tool":
                fn_part = {
                    "functionResponse": {
                        "name": msg.name or "tool",
                        "response": {"result": msg.content},
                    }
                }
                if contents and contents[-1]["role"] == "user" and all("functionResponse" in p for p in contents[-1]["parts"]):
                    contents[-1]["parts"].append(fn_part)
                else:
                    contents.append({"role": "user", "parts": [fn_part]})
            else:
                contents.append({"role": "user", "parts": [{"text": msg.content or " "}]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if sys_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": t.name, "description": t.description, "parameters": t.parameters}
                        for t in tools
                    ]
                }
            ]
        return payload

    async def generate(
        self,
        messages: list[ChatMessage],
        model: str,
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        key = self._require_key()
        payload = self._build_payload(messages, tools, temperature, max_tokens)
        resp = await self._request_with_retry(
            "POST",
            f"/models/{model}:generateContent",
            params={"key": key},
            json_body=payload,
        )
        data = resp.json()
        cand = (data.get("candidates") or [{}])[0]
        parts = cand.get("content", {}).get("parts", [])
        texts: list[str] = []
        tool_calls: list[ToolCall] = []
        for idx, part in enumerate(parts):
            if "text" in part:
                texts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_tc_{idx}",
                        name=fc.get("name", ""),
                        arguments=fc.get("args", {}),
                    )
                )
        usage_raw = data.get("usageMetadata") or {}
        pt = int(usage_raw.get("promptTokenCount") or 0)
        ct = int(usage_raw.get("candidatesTokenCount") or 0)
        return ProviderResponse(
            content="\n".join(texts),
            model=model,
            provider=self.name,
            tool_calls=tool_calls,
            usage=TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct, cost_usd=estimate_cost(model, pt, ct)),
            finish_reason=cand.get("finishReason") or "STOP",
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
        resp = await self.generate(messages, model, tools=tools, temperature=temperature, max_tokens=max_tokens)
        if resp.content:
            yield StreamEvent(delta_text=resp.content)
        yield StreamEvent(tool_calls=resp.tool_calls, usage=resp.usage, done=True)

    async def health_check(self) -> ProviderHealth:
        start = time.monotonic()
        try:
            models = await self.list_models()
            latency = round((time.monotonic() - start) * 1000, 1)
            return ProviderHealth(
                provider=self.name,
                healthy=True,
                latency_ms=latency,
                message=f"Connected ({len(models)} models)",
                models_count=len(models),
            )
        except Exception as exc:
            err = self._normalize_http_error(exc)
            return ProviderHealth(provider=self.name, healthy=False, message=str(err))
