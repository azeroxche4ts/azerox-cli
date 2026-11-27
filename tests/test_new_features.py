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


def test_clear_starts_new_conversation(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"content": "Reply"}, "prompt_eval_count": 5, "eval_count": 5},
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
        old_session_id = app.session_id
        await app.orchestrator.execute_goal("hello")
        assert len(app.orchestrator.history) == 2

        assert await app.handle_input("/clear") is True
        assert app.orchestrator.history == []
        assert app.session_id != old_session_id
        assert await app.store.get_session(app.session_id) is not None

    asyncio.run(_run())


def test_open_command_and_clickable_file_links(tmp_path: Path) -> None:
    import io

    buf = io.StringIO()
    ui = TerminalUI(console=Console(file=buf, force_terminal=False))
    app = AzeroxApp(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        ui=ui,
    )

    async def _run() -> None:
        await app.initialize()
        change = app.patches.write_file("hello.py", "print('hi')\n", owner="engineer")
        ui.print_file_links([(change.rel_path, change.path, change.previous_content is None)])
        assert "hello.py" in buf.getvalue()
        assert "created" in buf.getvalue()

        assert await app.handle_input("/open hello.py") is True
        rendered = buf.getvalue()
        assert "hello.py" in rendered
        assert "print('hi')" in rendered

    asyncio.run(_run())
