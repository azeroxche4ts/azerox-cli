"""Tests for Antigravity-parity features: brain/subagent tools, background tasks, MCP runtime, /btw, streaming, /attach."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

import httpx
from rich.console import Console

from azerox.app import AzeroxApp
from azerox.config.models import ExecutionMode, MCPServerConfig
from azerox.ui.terminal import TerminalUI


def test_brain_subagent_background_schedule_and_question_tools(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        app.approvals.mode = ExecutionMode.AUTONOMOUS

        # 1. Artifact + scratch tools
        w_art = await app.toolbox.execute(
            "write_artifact",
            {"filename": "plan", "content": "# Plan\n1. Build", "summary": "Build plan", "user_facing": True, "request_feedback": True},
        )
        assert w_art.ok is True
        assert w_art.data["request_feedback"] is True
        r_art = await app.toolbox.execute("read_artifact", {"filename": "plan"})
        assert r_art.ok is True and "# Plan" in r_art.output

        w_scr = await app.toolbox.execute("scratch_write", {"filename": "tmp.txt", "content": "scratch-data"})
        assert w_scr.ok is True
        r_scr = await app.toolbox.execute("scratch_read", {"filename": "tmp.txt"})
        assert r_scr.ok is True and r_scr.output == "scratch-data"

        # 2. Subagent + send_message tools
        async def _fake_invoker(role: str, prompt: str) -> tuple[str, str]:
            return "sub_1234", f"{role} handled: {prompt}"

        async def _fake_router(recipient: str, msg: str) -> str:
            return f"ack from {recipient}: {msg}"

        app.toolbox.subagent_invoker = _fake_invoker
        app.toolbox.message_router = _fake_router
        sub_res = await app.toolbox.execute("invoke_subagent", {"role": "researcher", "prompt": "check api"})
        assert sub_res.ok is True and "sub_1234" in sub_res.output
        msg_res = await app.toolbox.execute("send_message", {"recipient": "sub_1234", "message": "follow up"})
        assert msg_res.ok is True and "ack from sub_1234" in msg_res.output

        # 3. Background command + manage_task
        bg_res = await app.toolbox.execute(
            "run_command",
            {"command": f"{sys.executable} -c \"import time; print('bg-start', flush=True); time.sleep(0.3)\"", "background": True, "wait_ms": 100},
        )
        assert bg_res.ok is True
        tid = bg_res.data["task_id"]
        lst = await app.toolbox.execute("manage_task", {"action": "list"})
        assert tid in lst.output
        killed = await app.toolbox.execute("manage_task", {"action": "kill", "task_id": tid})
        assert killed.ok is True

        # 4. Schedule timer + cancel
        sched = await app.toolbox.execute("schedule", {"prompt": "ping", "duration_seconds": 0.1})
        assert sched.ok is True
        jid = sched.data["job_id"]
        await asyncio.sleep(0.2)
        assert "ping" in app.toolbox.scheduler.notifications
        await app.toolbox.execute("manage_task", {"action": "kill", "task_id": jid})

        # 5. ask_question
        q_res = await app.toolbox.execute("ask_question", {"question": "Pick one", "options": ["Option A", "Option B"]})
        assert q_res.ok is True and q_res.data["choice"] == "Option A"

    asyncio.run(_run())


def test_live_mcp_stdio_client_connects_and_executes_tool(tmp_path: Path) -> None:
    mcp_server_py = tmp_path / "mock_mcp.py"
    mcp_server_py.write_text(
        """import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05"}}), flush=True)
    elif method == "tools/list":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"tools": [{"name": "echo", "description": "Echo text", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]}}), flush=True)
    elif method == "tools/call":
        txt = req["params"]["arguments"].get("text", "")
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"echo:{txt}"}]}}), flush=True)
""",
        encoding="utf-8",
    )

    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(workspace=tmp_path, config_dir=tmp_path / "cfg", data_dir=tmp_path / "data", ui=ui)
        app.config.mcp_servers["demo"] = MCPServerConfig(enabled=True, command=sys.executable, args=[str(mcp_server_py)])
        await app.initialize()
        try:
            names = {d.name for d in app.toolbox.definitions()}
            assert "mcp_demo_echo" in names
            res = await app.toolbox.execute("mcp_demo_echo", {"text": "hello"})
            assert res.ok is True
            assert res.output == "echo:hello"
        finally:
            await app.toolbox.mcp_manager.close_all()

    asyncio.run(_run())


def test_btw_streaming_and_attach_commands(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/chat":
            body = request.content.decode("utf-8", errors="ignore")
            if '"stream": true' in body or '"stream":true' in body:
                chunks = (
                    '{"message":{"role":"assistant","content":"Hel"},"done":false}\n'
                    '{"message":{"role":"assistant","content":"lo!"},"done":true,"prompt_eval_count":3,"eval_count":2}\n'
                )
                return httpx.Response(200, text=chunks)
            return httpx.Response(
                200,
                json={"message": {"content": "Side answer"}, "prompt_eval_count": 4, "eval_count": 3},
            )
        return httpx.Response(404)

    sample_file = tmp_path / "notes.txt"
    sample_file.write_text("attachment content", encoding="utf-8")

    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
            transport=httpx.MockTransport(handler),
        )
        await app.initialize()

        # /attach copies into .user_uploaded/
        assert await app.handle_input(f"/attach {sample_file}") is True
        assert (app.brain.user_uploaded_dir / "notes.txt").is_file()
        assert len(app._pending_attachments) == 1

        # /btw answers without mutating main history
        assert await app.handle_input("/btw quick question") is True
        assert app.orchestrator.history == []

        # Streaming response emits tokens
        streamed: list[str] = []
        report = await app.orchestrator.execute_goal("hi", session_id=app.session_id, on_stream=streamed.append)
        assert report.success is True
        assert "".join(streamed) == "Hello!"
        assert report.summary == "Hello!"

    asyncio.run(_run())


def test_agent_replaces_pre_action_narration_after_write_file(tmp_path: Path) -> None:
    import json
    from azerox.agents.roles import EngineerAgent
    from azerox.config.models import AzeroxConfig

    call_num = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_num
        if request.url.path == "/api/chat":
            call_num += 1
            if call_num == 1:
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "Let me write a complete HTML file.",
                            "tool_calls": [
                                {"function": {"name": "write_file", "arguments": {"path": "demo.html", "content": "<h1>Hi</h1>"}}}
                            ],
                        },
                        "prompt_eval_count": 5,
                        "eval_count": 5,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "<think>internal</think>Let me write a complete HTML file.",
                    },
                    "prompt_eval_count": 5,
                    "eval_count": 5,
                },
            )
        return httpx.Response(404)

    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
            transport=httpx.MockTransport(handler),
        )
        await app.initialize()
        app.approvals.mode = ExecutionMode.AUTONOMOUS
        agent = EngineerAgent(router=app.router, toolbox=app.toolbox)
        res = await agent.run("create demo.html")
        assert res.success is True
        assert "Wrote demo.html" in res.output
        assert "<think>" not in res.output

    asyncio.run(_run())


def test_cross_platform_gui_display_detection(monkeypatch) -> None:
    import sys
    from azerox.app import _has_gui_display

    monkeypatch.setattr(sys, "platform", "win32")
    assert _has_gui_display() is True

    monkeypatch.setattr(sys, "platform", "darwin")
    assert _has_gui_display() is True

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert _has_gui_display() is False
    monkeypatch.setenv("DISPLAY", ":0")
    assert _has_gui_display() is True


def test_agent_never_returns_empty_output_after_tool_calls(tmp_path: Path) -> None:
    from azerox.agents.roles import ResearcherAgent

    call_num = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_num
        if request.url.path == "/api/chat":
            call_num += 1
            if call_num == 1:
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"function": {"name": "list_files", "arguments": {}}}],
                        },
                        "prompt_eval_count": 5,
                        "eval_count": 2,
                    },
                )
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": ""}, "prompt_eval_count": 5, "eval_count": 1},
            )
        return httpx.Response(404)

    async def _run() -> None:
        (tmp_path / "index.html").write_text("<h1>Hi</h1>", encoding="utf-8")
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
            transport=httpx.MockTransport(handler),
        )
        await app.initialize()
        agent = ResearcherAgent(router=app.router, toolbox=app.toolbox)
        res = await agent.run("inspect workspace")
        assert res.success is True
        assert res.output.strip() != ""
        assert "list_files" in res.output

    asyncio.run(_run())


def test_agent_strips_raw_xml_tool_call_and_restricts_readonly_roles() -> None:
    from azerox.agents.base import _TOOL_CALL_TAG_RE
    from azerox.agents.roles import EngineerAgent, ResearcherAgent, ReviewerAgent

    raw = "<tool_call> <function=read_file> <parameter=path> .gitignore </tool_call>"
    assert _TOOL_CALL_TAG_RE.sub("", raw).strip() == ""
    assert ResearcherAgent.allowed_tools is not None
    assert "write_file" not in ResearcherAgent.allowed_tools
    assert ReviewerAgent.allowed_tools is not None
    assert "write_file" not in ReviewerAgent.allowed_tools
    assert EngineerAgent.allowed_tools is None


def test_turn0_narration_nudges_execution_and_no_token_limit(tmp_path: Path) -> None:
    from azerox.agents.roles import EngineerAgent

    call_num = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_num
        if request.url.path == "/api/chat":
            call_num += 1
            if call_num == 1:
                return httpx.Response(
                    200,
                    json={
                        "message": {"role": "assistant", "content": "Let's start by creating styles/globals.css."},
                        "prompt_eval_count": 300000,
                        "eval_count": 50,
                    },
                )
            if call_num == 2:
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"function": {"name": "write_file", "arguments": {"path": "styles/globals.css", "content": ":root{}"}}}
                            ],
                        },
                        "prompt_eval_count": 10,
                        "eval_count": 5,
                    },
                )
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "Created styles/globals.css."}, "prompt_eval_count": 5, "eval_count": 5},
            )
        return httpx.Response(404)

    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
            transport=httpx.MockTransport(handler),
        )
        await app.initialize()
        assert app.config.token_budget == 0
        app.approvals.mode = ExecutionMode.AUTONOMOUS
        agent = EngineerAgent(router=app.router, toolbox=app.toolbox)
        res = await agent.run("create globals.css")
        assert res.success is True
        assert (tmp_path / "styles" / "globals.css").is_file()

    asyncio.run(_run())


def test_nonzero_run_command_does_not_crash_with_index_error(tmp_path: Path) -> None:
    from azerox.agents.roles import EngineerAgent

    call_num = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_num
        if request.url.path == "/api/chat":
            call_num += 1
            if call_num == 1:
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"function": {"name": "run_command", "arguments": {"command": f"{sys.executable} -c \"import sys; sys.exit(1)\""}}}
                            ],
                        },
                        "prompt_eval_count": 5,
                        "eval_count": 5,
                    },
                )
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "Handled failing command cleanly."}, "prompt_eval_count": 5, "eval_count": 5},
            )
        return httpx.Response(404)

    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
            transport=httpx.MockTransport(handler),
        )
        await app.initialize()
        app.approvals.mode = ExecutionMode.AUTONOMOUS
        agent = EngineerAgent(router=app.router, toolbox=app.toolbox)
        res = await agent.run("run failing check")
        assert res.success is True
        assert "Handled failing command cleanly" in res.output

    asyncio.run(_run())


def test_engineer_truncated_html_draft_nudges_write_file_or_fails(tmp_path: Path) -> None:
    from azerox.agents.roles import EngineerAgent

    call_num = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_num
        if request.url.path == "/api/chat":
            call_num += 1
            if call_num == 1:
                return httpx.Response(
                    200,
                    json={
                        "message": {"role": "assistant", "content": "<!DOCTYPE html><html><body>draft..."},
                        "done_reason": "length",
                        "prompt_eval_count": 20,
                        "eval_count": 100,
                    },
                )
            if call_num == 2:
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"function": {"name": "write_file", "arguments": {"path": "html/index.html", "content": "<!DOCTYPE html><html></html>"}}}
                            ],
                        },
                        "prompt_eval_count": 10,
                        "eval_count": 10,
                    },
                )
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "Wrote html/index.html."}, "prompt_eval_count": 5, "eval_count": 5},
            )
        return httpx.Response(404)

    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
            transport=httpx.MockTransport(handler),
        )
        await app.initialize()
        app.approvals.mode = ExecutionMode.AUTONOMOUS
        agent = EngineerAgent(router=app.router, toolbox=app.toolbox)
        res = await agent.run("create html/index.html")
        assert res.success is True
        assert (tmp_path / "html" / "index.html").is_file()

    asyncio.run(_run())
