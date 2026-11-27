"""Tests for adding multiple custom and preset AI API key sources."""

from __future__ import annotations

from pathlib import Path

from azerox.config.models import AzeroxConfig, ProviderConfig
from azerox.config.secrets import CUSTOM_PROVIDER_PRESETS, SecretVault
from azerox.providers.registry import build_registry
from azerox.routing.router import ModelRouter


def test_multiple_custom_and_preset_sources_register_and_route(tmp_path: Path) -> None:
    cfg = AzeroxConfig(default_provider="groq", default_model="llama-3.3-70b-versatile")
    cfg.providers["groq"] = ProviderConfig(
        enabled=True,
        base_url=CUSTOM_PROVIDER_PRESETS["groq"]["base_url"],
        default_model=CUSTOM_PROVIDER_PRESETS["groq"]["default_model"],
    )
    cfg.providers["deepseek"] = ProviderConfig(
        enabled=True,
        base_url=CUSTOM_PROVIDER_PRESETS["deepseek"]["base_url"],
        default_model=CUSTOM_PROVIDER_PRESETS["deepseek"]["default_model"],
    )
    cfg.providers["my_custom_api"] = ProviderConfig(
        enabled=True,
        base_url="https://llm.example.com/v1",
        default_model="custom-70b",
    )

    vault = SecretVault(config_dir=tmp_path)
    vault.set_key("groq", "gsk_test_123456")
    vault.set_key("deepseek", "sk-ds-123456")
    vault.set_key("my_custom_api", "sk-custom-123456")

    registry = build_registry(cfg, vault)
    assert registry.get("groq") is not None
    assert registry.get("deepseek") is not None
    assert registry.get("my_custom_api") is not None

    router = ModelRouter(cfg, registry)
    cloud = set(router.configured_cloud_providers())
    assert {"groq", "deepseek", "my_custom_api"}.issubset(cloud)
