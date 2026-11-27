"""Multi-provider AI gateway."""

from azerox.providers.base import (
    BaseProvider,
    ChatMessage,
    ModelCapabilities,
    ModelInfo,
    ProviderAuthError,
    ProviderCategory,
    ProviderError,
    ProviderHealth,
    ProviderRateLimitError,
    ProviderResponse,
    ProviderTimeoutError,
    ProviderUnavailableError,
    StreamEvent,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from azerox.providers.registry import ProviderRegistry, build_registry, register_provider_plugin

__all__ = [
    "BaseProvider",
    "ChatMessage",
    "ModelCapabilities",
    "ModelInfo",
    "ProviderAuthError",
    "ProviderCategory",
    "ProviderError",
    "ProviderHealth",
    "ProviderRateLimitError",
    "ProviderRegistry",
    "ProviderResponse",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "StreamEvent",
    "TokenUsage",
    "ToolCall",
    "ToolDefinition",
    "build_registry",
    "register_provider_plugin",
]
