"""Tests for multi-provider agent collaboration when multiple API keys are configured."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from azerox.app import AzeroxApp
from azerox.config.models import AgentRole, AzeroxConfig
from azerox.config.secrets import SecretVault
from azerox.providers.registry import build_registry
from azerox.routing.policies import RoutingRequest
from azerox.routing.router import ModelRouter


def test_multi_provider_distributes_roles_across_keyed_providers(tmp_path: Path) -> None:
    cfg = AzeroxConfig(default_provider="auto", default_model="auto")
    vault = SecretVault(config_dir=tmp_path)
    vault.set_key("gemini", "AIzaSyGeminiKey12345")
    vault.set_key("openai", "sk-openai-12345")
    vault.set_key("anthropic", "sk-ant-12345")

    registry = build_registry(cfg, vault)
    router = ModelRouter(cfg, registry)

    assert set(router.configured_cloud_providers()) == {"anthropic", "gemini", "openai"}

    planner = router.resolve(RoutingRequest(role=AgentRole.PLANNER))
    researcher = router.resolve(RoutingRequest(role=AgentRole.RESEARCHER))
    engineer = router.resolve(RoutingRequest(role=AgentRole.ENGINEER))
    reviewer = router.resolve(RoutingRequest(role=AgentRole.REVIEWER))

    assert planner.provider_name in {"anthropic", "gemini", "openai"}
    assert researcher.provider_name == "gemini"
    assert engineer.provider_name == "anthropic"
    assert reviewer.provider_name == "openai"
    assert reviewer.provider_name != engineer.provider_name


def test_single_provider_keeps_all_roles_on_primary(tmp_path: Path) -> None:
    cfg = AzeroxConfig(default_provider="gemini", default_model="gemini-2.5-flash")
    vault = SecretVault(config_dir=tmp_path)
    vault.set_key("gemini", "AIzaSyGeminiKey12345")
    vault.set_key("openai", "sk-openai-12345")
    vault.set_key("anthropic", "sk-ant-12345")

    router = ModelRouter(cfg, build_registry(cfg, vault))
    assert router.resolve(RoutingRequest(role=AgentRole.ENGINEER)).provider_name == "gemini"
    assert router.resolve(RoutingRequest(role=AgentRole.ENGINEER)).model == "gemini-2.5-flash"
    assert router.resolve(RoutingRequest(role=AgentRole.REVIEWER)).provider_name == "gemini"
    assert router.resolve(RoutingRequest(role=AgentRole.REVIEWER)).model == "gemini-2.5-flash"


def test_multi_provider_orchestrator_integrates_tasks(tmp_path: Path) -> None:
    used_hosts: list[str] = []

    def multi_handler(request: httpx.Request) -> httpx.Response:
        used_hosts.append(request.url.host)
        if request.url.host == "generativelanguage.googleapis.com":
            if "/models" in request.url.path and request.method == "GET":
                return httpx.Response(200, json={"models": []})
            # Planner returns 2-step DAG: researcher + engineer
            text = (
                '```json\n'
                '[{"id":"t1","role":"researcher","title":"Research","description":"Inspect context","dependencies":[],"owned_paths":[]},'
                '{"id":"t2","role":"engineer","title":"Implement","description":"Build feature","dependencies":["t1"],"owned_paths":[]}]\n'
                '```'
            )
            if "Inspect context" in request.content.decode("utf-8", errors="ignore"):
                text = "Researcher findings from Gemini."
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": text}]}}],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 10, "totalTokenCount": 20},
                },
            )
        if request.url.host == "api.openai.com":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Engineer implementation from OpenAI."}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                },
            )
        return httpx.Response(404)

    cfg_dir = tmp_path / "cfg"
    vault = SecretVault(config_dir=cfg_dir)
    vault.set_key("gemini", "AIzaSyGeminiKey12345")
    vault.set_key("openai", "sk-openai-12345")

    app = AzeroxApp(
        workspace=tmp_path,
        config_dir=cfg_dir,
        data_dir=tmp_path / "data",
        provider_override="auto",
        model_override="auto",
        transport=httpx.MockTransport(multi_handler),
    )

    async def _run() -> None:
        await app.initialize()
        report = await app.orchestrator.execute_goal("implement multi-provider feature")
        assert report.success is True
        assert "gemini/gemini-2.5-flash" in report.summary
        assert "openai/gpt-4o-mini" in report.summary
        assert "generativelanguage.googleapis.com" in used_hosts
        assert "api.openai.com" in used_hosts

    asyncio.run(_run())
