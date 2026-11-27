"""Tests for conversation memory, web_search tool, and /mcp server manager."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from rich.console import Console

from azerox.app import AzeroxApp
from azerox.ui.terminal import TerminalUI


def test_multi_turn_conversation_memory(tmp_path: Path) -> None:
    seen_payloads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/chat":
            body = request.content.decode("utf-8", errors="ignore")
            seen_payloads.append(body)
            return httpx.Response(
                200,
                json={"message": {"content": f"Reply #{len(seen_payloads)}"}, "prompt_eval_count": 5, "eval_count": 5},
            )
        return httpx.Response(404)

    app = AzeroxApp(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        ui=TerminalUI(console=Console(quiet=True)),
        transport=httpx.MockTransport(handler),
    )

    async def _run() -> None:
        await app.initialize()
        await app.orchestrator.execute_goal("hello")
        await app.orchestrator.execute_goal("hi")
        assert len(app.orchestrator.history) == 4
        assert "hello" in seen_payloads[1]

    asyncio.run(_run())


def test_mcp_slash_commands(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        assert await app.handle_input("/mcp add github npx -y @modelcontextprotocol/server-github") is True
        assert "github" in app.config.mcp_servers
        assert app.config.mcp_servers["github"].command == "npx"
        assert await app.handle_input("/mcp disable github") is True
        assert app.config.mcp_servers["github"].enabled is False
        assert await app.handle_input("/mcp enable github") is True
        assert app.config.mcp_servers["github"].enabled is True
        assert await app.handle_input("/mcp list") is True
        assert await app.handle_input("/mcp remove github") is True
        assert "github" not in app.config.mcp_servers

    asyncio.run(_run())


def test_web_search_tool_registered(tmp_path: Path) -> None:
    app = AzeroxApp(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        ui=TerminalUI(console=Console(quiet=True)),
    )
    names = {d.name for d in app.toolbox.definitions()}
    assert "web_search" in names
