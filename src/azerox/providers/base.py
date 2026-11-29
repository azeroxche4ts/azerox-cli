"""Unified AI provider abstraction, normalized errors, and data models."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import httpx

from azerox.config.secrets import redact_secrets


class ProviderError(RuntimeError):
    """Base normalized error raised by any AI provider adapter."""

    def __init__(self, provider: str, message: str, status_code: int | None = None) -> None:
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"[{provider}] {redact_secrets(message)}")


class ProviderAuthError(ProviderError):
    """Authentication or invalid API key error."""


class ProviderRateLimitError(ProviderError):
    """Rate limit or quota exceeded error."""


class ProviderTimeoutError(ProviderError):
    """Request timeout error."""


class ProviderUnavailableError(ProviderError):
    """Provider endpoint unreachable or down."""


@dataclass(frozen=True)
class ModelCapabilities:
    """Declared or detected capabilities for a model."""

    tools: bool = False
    vision: bool = False
    reasoning: bool = False
    streaming: bool = True
    context_window: int = 8192


@dataclass(frozen=True)
class ModelInfo:
    """Metadata about a discovered or configured model."""

    id: str
    provider: str
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    description: str = ""


@dataclass(frozen=True)
class ToolDefinition:
    """JSON-schema tool definition passed to capable models."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    """Structured tool call emitted by a model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatMessage:
    """Provider-agnostic chat message."""

    role: str  # system | user | assistant | tool
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass
class TokenUsage:
    """Token consumption and estimated USD cost."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class ProviderResponse:
    """Normalized non-streaming response."""

    content: str
    model: str
    provider: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str = "stop"


@dataclass
class StreamEvent:
    """Normalized streaming event."""

    delta_text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage | None = None
    done: bool = False


@dataclass
class ProviderHealth:
    """Health check result for a provider."""

    provider: str
    healthy: bool
    latency_ms: float | None = None
    message: str = ""
    models_count: int = 0


# Approximate pricing table (USD per 1M tokens) for cost estimation when provider omits it.
DEFAULT_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "o3-mini": (1.10, 4.40),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost from known model pricing; returns 0.0 for local/unknown."""
    in_price, out_price = DEFAULT_PRICING_PER_1M.get(model, (0.0, 0.0))
    return round(
        (prompt_tokens / 1_000_000) * in_price + (completion_tokens / 1_000_000) * out_price,
        6,
    )


class ProviderCategory(StrEnum):
    """Top-level model/provider categories."""

    LOCAL_MODEL = "LOCAL MODEL"
    API_CLOUD = "API CLOUD"
    OTHER_PROVIDER = "OTHER PROVIDER"


class BaseProvider(ABC):
    """Abstract base class for all AI model provider adapters."""

    name: str = "base"
    is_local: bool = False
    category: ProviderCategory = ProviderCategory.OTHER_PROVIDER

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout_seconds),
            transport=self._transport,
        )

    def _normalize_http_error(self, exc: Exception) -> ProviderError:
        if isinstance(exc, ProviderError):
            return exc
        if isinstance(exc, httpx.TimeoutException):
            return ProviderTimeoutError(self.name, f"Request timed out after {self.timeout_seconds}s")
        if isinstance(exc, httpx.ConnectError):
            return ProviderUnavailableError(self.name, f"Cannot connect to {self.base_url}")
        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code
            try:
                raw_text = exc.response.text[:300]
            except httpx.ResponseNotRead:
                raw_text = f"HTTP {code}"
            body = redact_secrets(raw_text, [self.api_key] if self.api_key else ())
            if code in (401, 403):
                return ProviderAuthError(self.name, f"Authentication failed ({code}): {body}", code)
            if code == 429:
                return ProviderRateLimitError(self.name, f"Rate limited ({code}): {body}", code)
            if code >= 500:
                return ProviderUnavailableError(self.name, f"Server error ({code}): {body}", code)
            return ProviderError(self.name, f"HTTP {code}: {body}", code)
        return ProviderError(self.name, str(exc))

    async def _request_with_retry(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with self._client() as client:
                    resp = await client.request(
                        method,
                        path,
                        headers=headers,
                        json=json_body,
                        params=params,
                    )
                    resp.raise_for_status()
                    return resp
            except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                should_retry = isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)) or (
                    isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (429, 502, 503, 504)
                )
                if not should_retry or attempt >= self.max_retries:
                    raise self._normalize_http_error(exc) from exc
                await asyncio.sleep(min(0.5 * (2**attempt), 1.5))
        raise self._normalize_http_error(last_exc or RuntimeError("Unknown provider failure"))

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]:
        """Discover available models from the provider."""

    @abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
        model: str,
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> ProviderResponse:
        """Generate a complete response."""

    @abstractmethod
    async def stream(
        self,
        messages: list[ChatMessage],
        model: str,
        *,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AsyncIterator[StreamEvent]:
        """Stream response tokens and tool calls."""

    @abstractmethod
    async def health_check(self) -> ProviderHealth:
        """Verify connectivity and credentials."""
