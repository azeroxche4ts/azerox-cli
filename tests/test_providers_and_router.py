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

    from azerox.providers.base import ToolCall

    payload = GeminiProvider._build_payload(
        [
            ChatMessage(role="user", content="list files"),
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="gemini_tc_0", name="list_files", arguments={"path": "."})],
            ),
            ChatMessage(role="tool", content='["index.html"]', tool_call_id="gemini_tc_0", name="list_files"),
        ],
        tools=None,
        temperature=0.2,
        max_tokens=512,
    )
    assert payload["contents"][1] == {
        "role": "model",
        "parts": [{"functionCall": {"name": "list_files", "args": {"path": "."}}}],
    }
    assert payload["contents"][2] == {
        "role": "user",
        "parts": [{"functionResponse": {"name": "list_files", "response": {"result": '["index.html"]'}}}],
    }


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


def test_router_prefers_keyed_cloud_over_local_and_resolves_auto_model(tmp_path) -> None:
    from azerox.config.models import ProviderConfig

    cfg = AzeroxConfig(
        default_provider="nvidia",
        default_model="auto",
        fallback_provider="ollama",
        fallback_model="qwen3:4b",
        providers={
            "nvidia": ProviderConfig(
                enabled=True,
                base_url="https://integrate.api.nvidia.com/v1",
                default_model="auto",
            ),
            "gemini": ProviderConfig(
                enabled=True,
                base_url="https://generativelanguage.googleapis.com/v1beta",
                default_model="auto",
            ),
        },
    )
    vault = SecretVault(config_dir=tmp_path)
    vault.set_key("gemini", "AIzaSyTestKey1234567890")
    reg = build_registry(cfg, vault)
    router = ModelRouter(cfg, reg)

    # Without an nvidia key, router should use keyed cloud (gemini) instead of local ollama
    decision = router.resolve(RoutingRequest(role="planner"))
    assert decision.provider_name == "gemini"
    assert decision.model == "gemini-2.5-flash"
    assert decision.is_fallback is True

    # With an nvidia key and default_model='auto', router should resolve concrete preset model
    vault.set_key("nvidia", "nvapi-test-key-123456")
    reg2 = build_registry(cfg, vault)
    router2 = ModelRouter(cfg, reg2)
    decision2 = router2.resolve(RoutingRequest(role="planner"))
    assert decision2.provider_name == "nvidia"
    assert decision2.model == "meta/llama-3.1-70b-instruct"
    assert decision2.is_fallback is False

    # next_fallback should work when default_model='auto'
    nxt = router2.next_fallback("planner", tried={("nvidia", "meta/llama-3.1-70b-instruct")}, current_provider="nvidia")
    assert nxt is not None
    assert nxt[0].name == "gemini"
    assert nxt[1] == "gemini-2.5-flash"


def test_conversational_tell_me_about_you() -> None:
    from azerox.agents.orchestrator import _is_conversational_greeting

    assert _is_conversational_greeting("tell me about you") is True
    assert _is_conversational_greeting("tell me about yourself") is True


def test_gemini_rate_limit_rotates_to_other_gemini_models_first(tmp_path) -> None:
    from azerox.config.models import ProviderConfig

    def gem_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models") and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                        {"name": "models/gemini-3-flash-preview", "supportedGenerationMethods": ["generateContent"]},
                        {"name": "models/gemma-4-31b-it", "supportedGenerationMethods": ["generateContent"]},
                    ]
                },
            )
        return httpx.Response(404)

    cfg = AzeroxConfig(
        default_provider="gemini",
        default_model="auto",
        providers={
            "gemini": ProviderConfig(
                enabled=True,
                base_url="https://generativelanguage.googleapis.com/v1beta",
                default_model="auto",
            ),
        },
    )
    vault = SecretVault(config_dir=tmp_path)
    vault.set_key("gemini", "AIzaSyTestKey1234567890")
    vault.set_key("groq", "gsk_test_key_1234567890")
    reg = build_registry(cfg, vault, transport=httpx.MockTransport(gem_handler))
    router = ModelRouter(cfg, reg)

    nxt1 = asyncio.run(
        router.next_fallback_async(
            "planner",
            tried={("gemini", "gemini-2.5-flash")},
            current_provider="gemini",
            current_model="gemini-2.5-flash",
        )
    )
    assert nxt1 is not None
    assert nxt1[0].name == "gemini"
    assert nxt1[1] != "gemini-2.5-flash"

    # Also discovers live models like gemma-4-31b-it on gemini after static fallbacks are exhausted
    tried_all_static = {("gemini", m) for m in (
        "gemini-2.5-flash",
        "gemini-flash-latest",
        "gemini-2.5-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite-preview",
        "gemini-2.0-flash",
        "gemma-3-27b-it",
    )}
    nxt2 = asyncio.run(
        router.next_fallback_async(
            "planner",
            tried=tried_all_static,
            current_provider="gemini",
            current_model="gemma-3-27b-it",
        )
    )
    assert nxt2 is not None
    assert nxt2[0].name == "gemini"
    assert nxt2[1] == "gemma-4-31b-it"


def test_auto_mode_exhausts_provider_models_then_switches_provider(tmp_path) -> None:
    from azerox.config.models import ProviderConfig

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.groq.com":
            if request.url.path.endswith("/models") and request.method == "GET":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "llama-3.3-70b-versatile"}, {"id": "llama-3.1-8b-instant"}]},
                )
            return httpx.Response(404, text="model not found")
        if request.url.host == "generativelanguage.googleapis.com":
            if request.url.path.endswith("/models") and request.method == "GET":
                return httpx.Response(200, json={"models": []})
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "ok-from-gemini"}]}}],
                    "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
                },
            )
        return httpx.Response(404)

    cfg = AzeroxConfig(
        default_provider="auto",
        default_model="auto",
        providers={
            "groq": ProviderConfig(enabled=True, base_url="https://api.groq.com/openai/v1", default_model="auto"),
            "gemini": ProviderConfig(enabled=True, base_url="https://generativelanguage.googleapis.com/v1beta", default_model="auto"),
        },
    )
    vault = SecretVault(config_dir=tmp_path)
    vault.set_key("groq", "gsk_test_123456")
    vault.set_key("gemini", "AIzaSyTestKey1234567890")
    reg = build_registry(cfg, vault, transport=httpx.MockTransport(handler))
    router = ModelRouter(cfg, reg)

    tried: set[tuple[str, str]] = {("groq", "llama-3.3-70b-versatile")}
    # Step 1: stays on groq and switches to its other discovered model
    nxt1 = asyncio.run(
        router.next_fallback_async("planner", tried, current_provider="groq", current_model="llama-3.3-70b-versatile")
    )
    assert nxt1 is not None
    assert nxt1[0].name == "groq"
    assert nxt1[1] == "llama-3.1-8b-instant"

    # Step 2: once all groq models fail, switches to next provider (gemini)
    tried.add(("groq", "llama-3.1-8b-instant"))
    nxt2 = asyncio.run(
        router.next_fallback_async("planner", tried, current_provider="groq", current_model="llama-3.1-8b-instant")
    )
    assert nxt2 is not None
    assert nxt2[0].name == "gemini"
    assert nxt2[1] == "gemini-2.5-flash"

    # Step 3: auth/connection failure skips remaining models on current provider immediately
    nxt_skip = asyncio.run(
        router.next_fallback_async(
            "planner",
            {("groq", "llama-3.3-70b-versatile")},
            current_provider="groq",
            current_model="llama-3.3-70b-versatile",
            skip_same_provider=True,
        )
    )
    assert nxt_skip is not None
    assert nxt_skip[0].name == "gemini"


def test_openai_compatible_stream_error_reads_body_cleanly() -> None:
    def err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text='{"error":"rate limit"}')

    prov = OpenAICompatibleProvider(
        base_url="http://localhost:3001/v1",
        api_key="freellmapi-test",
        provider_name="freellmapi",
        max_retries=0,
        transport=httpx.MockTransport(err_handler),
    )

    async def _run() -> None:
        async for _ in prov.stream([ChatMessage(role="user", content="hello")], "gpt-oss-120b"):
            pass

    with pytest.raises(ProviderRateLimitError, match="rate limit"):
        asyncio.run(_run())
