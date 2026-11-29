"""Tests for intent-aware prompt routing and fallback planning."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from azerox.agents.orchestrator import _fallback_plan_for_goal, _is_conversational_greeting
from azerox.app import AzeroxApp
from azerox.config.models import AgentRole


def test_greeting_detection() -> None:
    assert _is_conversational_greeting("hi")
    assert _is_conversational_greeting("HI!")
    assert _is_conversational_greeting("hello")
    assert not _is_conversational_greeting("implement login endpoint")


def test_fallback_plan_routes_by_question_type() -> None:
    roles = {r.value for r in AgentRole}

    sec = _fallback_plan_for_goal("audit this repo for security vulnerabilities", roles)
    assert len(sec) == 1 and sec[0].role == "security"

    q = _fallback_plan_for_goal("what is the architecture of this app?", roles)
    assert len(q) == 1 and q[0].role == "researcher"

    dbg = _fallback_plan_for_goal("debug this traceback in auth.py", roles)
    assert len(dbg) == 1 and dbg[0].role == "debugger"

    build = _fallback_plan_for_goal("implement a rate limiter middleware", roles)
    assert [n.role for n in build] == ["researcher", "engineer", "reviewer"]

    build_with_sec = _fallback_plan_for_goal(
        "Build a fitness website.\nPhase 11: Security, accessibility, and error handling.",
        roles,
    )
    assert [n.role for n in build_with_sec] == ["researcher", "engineer", "reviewer"]

    built_html = _fallback_plan_for_goal("built a html file for your current working style preview", roles)
    assert [n.role for n in built_html] == ["researcher", "engineer", "reviewer"]


def test_conversational_prompt_bypasses_developer_pipeline(tmp_path: Path) -> None:
    calls: list[str] = []

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/chat":
            calls.append(request.url.path)
            return httpx.Response(
                200,
                json={"message": {"content": "Hello! How can I help you today?"}, "prompt_eval_count": 5, "eval_count": 8},
            )
        return httpx.Response(404)

    app = AzeroxApp(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        transport=httpx.MockTransport(ollama_handler),
    )

    async def _run() -> None:
        await app.initialize()
        report = await app.orchestrator.execute_goal("hi")
        assert report.success is True
        assert "Hello" in report.summary
        assert len(calls) == 1

    asyncio.run(_run())
