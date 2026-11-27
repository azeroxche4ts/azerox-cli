from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from azerox.config.models import AzeroxConfig
from azerox.config.secrets import SecretVault
from azerox.providers.anthropic_provider import AnthropicProvider
from azerox.providers.base import ChatMessage, ProviderAuthError, ProviderCategory, ProviderRateLimitError
from azerox.providers.gemini_provider import GeminiProvider
from azerox.providers.ollama import OllamaProvider
from azerox.providers.openai_compatible import OpenAICompatibleProvider
from azerox.providers.registry import build_registry
from azerox.routing.policies import RoutingRequest
from azerox.routing.router import ModelRouter


def test_ollama_discovery_and_generate() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b", "details": {"parameter_size": "4B"}}]})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": "Hello from qwen3"},
                    "prompt_eval_count": 12,
                    "eval_count": 8,
                    "done_reason": "stop",
                },
            )
        return httpx.Response(404)

    prov = OllamaProvider(transport=httpx.MockTransport(handler))
    models = asyncio.run(prov.list_models())
    assert len(models) == 1
    assert models[0].id == "qwen3:4b"
    assert models[0].capabilities.tools is True

    resp = asyncio.run(prov.generate([ChatMessage(role="user", content="hi")], "qwen3:4b"))
    assert resp.content == "Hello from qwen3"
    assert resp.usage.total_tokens == 20


def test_openai_anthropic_gemini_and_errors() -> None:
    def openai_handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") == "Bearer bad-key":
            return httpx.Response(401, text="invalid api key bad-key")
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        return httpx.Response(429, text="rate limit")

    bad_oa = OpenAICompatibleProvider(api_key="bad-key", max_retries=0, transport=httpx.MockTransport(openai_handler))
    with pytest.raises(ProviderAuthError):
        asyncio.run(bad_oa.generate([ChatMessage(role="user", content="hi")], "gpt-4o-mini"))

    good_oa = OpenAICompatibleProvider(api_key="sk-good-1234567890", transport=httpx.MockTransport(openai_handler))
    oa_resp = asyncio.run(good_oa.generate([ChatMessage(role="user", content="hi")], "gpt-4o-mini"))
    assert oa_resp.content == "ok"
    assert oa_resp.usage.cost_usd > 0

    def anth_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "claude-3-5-sonnet-latest",
                "content": [{"type": "text", "text": "claude-ok"}],
                "usage": {"input_tokens": 10, "output_tokens": 4},
                "stop_reason": "end_turn",
            },
        )

    anth = AnthropicProvider(api_key="sk-ant-1234567890", transport=httpx.MockTransport(anth_handler))
    assert asyncio.run(anth.generate([ChatMessage(role="user", content="hi")], "claude-3-5-sonnet-latest")).content == "claude-ok"

    def gem_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "gemini-ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
            },
        )

    gem = GeminiProvider(api_key="AIzaSyTestKey1234567890", transport=httpx.MockTransport(gem_handler))
    assert asyncio.run(gem.generate([ChatMessage(role="user", content="hi")], "gemini-2.5-flash")).content == "gemini-ok"


def test_router_fallback_when_cloud_key_missing(tmp_path) -> None:
    cfg = AzeroxConfig(default_provider="openai", default_model="gpt-4o-mini", fallback_provider="ollama", fallback_model="qwen3:4b")
    vault = SecretVault(config_dir=tmp_path)
    reg = build_registry(cfg, vault)
    router = ModelRouter(cfg, reg)
    decision = router.resolve(RoutingRequest(role="engineer"))
    assert decision.provider_name == "ollama"
    assert decision.is_fallback is True

    assert reg.get("ollama").category == ProviderCategory.LOCAL_MODEL
    assert reg.get("openai").category == ProviderCategory.API_CLOUD
    assert reg.get("anthropic").category == ProviderCategory.API_CLOUD
    assert reg.get("gemini").category == ProviderCategory.API_CLOUD
    assert reg.get("openrouter").category == ProviderCategory.API_CLOUD
    custom = OpenAICompatibleProvider(provider_name="vllm")
    assert custom.category == ProviderCategory.OTHER_PROVIDER
