"""Plugin-extensible provider registry for AZEROX."""

from __future__ import annotations

from collections.abc import Callable

import httpx

from azerox.config.models import AzeroxConfig
from azerox.config.secrets import SecretVault
from azerox.providers.anthropic_provider import AnthropicProvider
from azerox.providers.base import BaseProvider, ProviderHealth
from azerox.providers.gemini_provider import GeminiProvider
from azerox.providers.ollama import OllamaProvider
from azerox.providers.openai_compatible import OpenAICompatibleProvider

ProviderFactory = Callable[[AzeroxConfig, SecretVault, httpx.AsyncBaseTransport | None], BaseProvider]


class ProviderRegistry:
    """Registry of configured AI providers and custom plugins."""

    def __init__(self) -> None:
        self._providers: dict[str, BaseProvider] = {}

    def register(self, name: str, provider: BaseProvider) -> None:
        self._providers[name.strip().lower()] = provider

    def get(self, name: str) -> BaseProvider | None:
        return self._providers.get(name.strip().lower())

    def list_names(self) -> list[str]:
        return sorted(self._providers.keys())

    def all_providers(self) -> dict[str, BaseProvider]:
        return dict(self._providers)

    async def health_check_all(self) -> dict[str, ProviderHealth]:
        results: dict[str, ProviderHealth] = {}
        for name, prov in self._providers.items():
            results[name] = await prov.health_check()
        return results


_PLUGIN_FACTORIES: dict[str, ProviderFactory] = {}


def register_provider_plugin(name: str, factory: ProviderFactory) -> None:
    """Register an external/plugin provider factory."""
    _PLUGIN_FACTORIES[name.strip().lower()] = factory


def build_registry(
    config: AzeroxConfig,
    vault: SecretVault,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ProviderRegistry:
    """Instantiate all enabled built-in and plugin providers."""
    registry = ProviderRegistry()
    prov_cfgs = config.providers

    ollama_cfg = prov_cfgs.get("ollama")
    if not ollama_cfg or ollama_cfg.enabled:
        registry.register(
            "ollama",
            OllamaProvider(
                base_url=(ollama_cfg.base_url if ollama_cfg and ollama_cfg.base_url else "http://127.0.0.1:11434"),
                timeout_seconds=ollama_cfg.timeout_seconds if ollama_cfg else 120.0,
                max_retries=ollama_cfg.max_retries if ollama_cfg else 1,
                transport=transport,
            ),
        )

    openai_cfg = prov_cfgs.get("openai")
    if not openai_cfg or openai_cfg.enabled:
        registry.register(
            "openai",
            OpenAICompatibleProvider(
                base_url=(openai_cfg.base_url if openai_cfg and openai_cfg.base_url else "https://api.openai.com/v1"),
                api_key=vault.get_key("openai"),
                timeout_seconds=openai_cfg.timeout_seconds if openai_cfg else 60.0,
                max_retries=openai_cfg.max_retries if openai_cfg else 2,
                provider_name="openai",
                transport=transport,
            ),
        )

    anth_cfg = prov_cfgs.get("anthropic")
    if not anth_cfg or anth_cfg.enabled:
        registry.register(
            "anthropic",
            AnthropicProvider(
                base_url=(anth_cfg.base_url if anth_cfg and anth_cfg.base_url else "https://api.anthropic.com"),
                api_key=vault.get_key("anthropic"),
                timeout_seconds=anth_cfg.timeout_seconds if anth_cfg else 60.0,
                max_retries=anth_cfg.max_retries if anth_cfg else 2,
                transport=transport,
            ),
        )

    gem_cfg = prov_cfgs.get("gemini")
    if not gem_cfg or gem_cfg.enabled:
        registry.register(
            "gemini",
            GeminiProvider(
                base_url=(
                    gem_cfg.base_url
                    if gem_cfg and gem_cfg.base_url
                    else "https://generativelanguage.googleapis.com/v1beta"
                ),
                api_key=vault.get_key("gemini"),
                timeout_seconds=gem_cfg.timeout_seconds if gem_cfg else 60.0,
                max_retries=gem_cfg.max_retries if gem_cfg else 2,
                transport=transport,
            ),
        )

    or_cfg = prov_cfgs.get("openrouter")
    if not or_cfg or or_cfg.enabled:
        registry.register(
            "openrouter",
            OpenAICompatibleProvider(
                base_url=(or_cfg.base_url if or_cfg and or_cfg.base_url else "https://openrouter.ai/api/v1"),
                api_key=vault.get_key("openrouter"),
                timeout_seconds=or_cfg.timeout_seconds if or_cfg else 60.0,
                max_retries=or_cfg.max_retries if or_cfg else 2,
                provider_name="openrouter",
                extra_headers={"HTTP-Referer": "https://azerox.local", "X-Title": "AZEROX"},
                transport=transport,
            ),
        )

    builtin_names = {"ollama", "openai", "anthropic", "gemini", "openrouter", "auto"}
    for extra_name, extra_cfg in prov_cfgs.items():
        if extra_name in builtin_names or not extra_cfg.enabled:
            continue
        registry.register(
            extra_name,
            OpenAICompatibleProvider(
                base_url=extra_cfg.base_url or "http://127.0.0.1:8000/v1",
                api_key=vault.get_key(extra_name),
                timeout_seconds=extra_cfg.timeout_seconds,
                max_retries=extra_cfg.max_retries,
                provider_name=extra_name,
                transport=transport,
            ),
        )

    for plugin_name, factory in _PLUGIN_FACTORIES.items():
        registry.register(plugin_name, factory(config, vault, transport))

    return registry
