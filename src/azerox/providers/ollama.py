"""Ollama local LLM provider adapter."""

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
    ProviderCategory,
    ProviderHealth,
    ProviderResponse,
    StreamEvent,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

_TOOL_CAPABLE_FAMILIES = ("qwen", "llama3.1", "llama3.2", "llama3.3", "mistral", "deepseek", "command-r")


class OllamaProvider(BaseProvider):
    """Adapter for local Ollama REST API (`/api/tags`, `/api/chat`)."""

    name = "ollama"
    is_local = True
    category = ProviderCategory.LOCAL_MODEL

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 1,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(base_url, api_key, timeout_seconds, max_retries, transport)

    def _infer_capabilities(self, model_name: str, details: dict[str, Any] | None = None) -> ModelCapabilities:
        lower = model_name.lower()
        supports_tools = any(fam in lower for fam in _TOOL_CAPABLE_FAMILIES)
        supports_vision = any(v in lower for v in ("vl", "vision", "llava"))
        supports_reasoning = any(r in lower for r in ("qwen3", "deepseek-r1", "qwq"))
        ctx = 32768 if "qwen3" in lower or "llama3" in lower else 8192
        return ModelCapabilities(
            tools=supports_tools,
            vision=supports_vision,
            reasoning=supports_reasoning,
            streaming=True,
            context_window=ctx,
        )

    async def list_models(self) -> list[ModelInfo]:
        resp = await self._request_with_retry("GET", "/api/tags")
        data = resp.json()
        models: list[ModelInfo] = []
        for item in data.get("models", []):
            name = item.get("name", "")
            if not name:
                continue
            caps = self._infer_capabilities(name, item.get("details"))
            models.append(
                ModelInfo(
                    id=name,
                    provider=self.name,
                    capabilities=caps,
                    description=f"Local Ollama model ({item.get('details', {}).get('parameter_size', 'unknown')})",
                )
            )
        return models

    def _format_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": tc.name, "arguments": tc.arguments}}
                    for tc in msg.tool_calls
                ]
            formatted.append(entry)
        return formatted

    def _format_tools(self, tools: list[ToolDefinition] | None) -> list[dict[str, Any]] | None:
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
    def _parse_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[ToolCall]:
        parsed: list[ToolCall] = []
        for idx, tc in enumerate(raw_calls or []):
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw": args}
            parsed.append(
                ToolCall(
                    id=tc.get("id", f"ollama_tc_{idx}"),
                    name=fn.get("name", ""),
                    arguments=args if isinstance(args, dict) else {},
                )
            )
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
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._format_messages(messages),
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        formatted_tools = self._format_tools(tools)
        if formatted_tools:
            payload["tools"] = formatted_tools

        resp = await self._request_with_retry("POST", "/api/chat", json_body=payload)
        data = resp.json()
        msg = data.get("message", {})
        prompt_t = int(data.get("prompt_eval_count") or 0)
        comp_t = int(data.get("eval_count") or 0)
        return ProviderResponse(
            content=msg.get("content", ""),
            model=model,
            provider=self.name,
            tool_calls=self._parse_tool_calls(msg.get("tool_calls")),
            usage=TokenUsage(
                prompt_tokens=prompt_t,
                completion_tokens=comp_t,
                total_tokens=prompt_t + comp_t,
                cost_usd=0.0,
            ),
            finish_reason=data.get("done_reason", "stop"),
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
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._format_messages(messages),
            "stream": True,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        formatted_tools = self._format_tools(tools)
        if formatted_tools:
            payload["tools"] = formatted_tools

        try:
            async with self._client() as client:
                async with client.stream("POST", "/api/chat", json=payload) as resp:
                    if resp.status_code >= 400:
                        await resp.aread()
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        msg = chunk.get("message", {})
                        done = bool(chunk.get("done", False))
                        usage = None
                        if done:
                            pt = int(chunk.get("prompt_eval_count") or 0)
                            ct = int(chunk.get("eval_count") or 0)
                            usage = TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct)
                        yield StreamEvent(
                            delta_text=msg.get("content", ""),
                            tool_calls=self._parse_tool_calls(msg.get("tool_calls")),
                            usage=usage,
                            done=done,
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
                message=f"Ollama running ({len(models)} models installed)",
                models_count=len(models),
            )
        except Exception as exc:
            err = self._normalize_http_error(exc)
            return ProviderHealth(provider=self.name, healthy=False, message=str(err))
