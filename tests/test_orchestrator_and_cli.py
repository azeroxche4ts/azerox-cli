from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from click.testing import CliRunner

from azerox.app import AzeroxApp
from azerox.cli import main as cli_main
from azerox.config.models import ExecutionMode
from azerox.tasks.persistence import StateStore
from azerox.tasks.scheduler import TaskGraph, TaskNode, TaskScheduler, TaskStatus


def test_sqlite_persistence_and_dag_scheduler(tmp_path: Path) -> None:
    store = StateStore(db_path=tmp_path / "azerox.db")
    asyncio.run(store.initialize())
    sid = asyncio.run(store.create_session(str(tmp_path), "assisted", "ollama", "qwen3:4b"))
    tid = asyncio.run(store.create_task(sid, "Build API", "Build FastAPI app"))
    asyncio.run(store.record_usage(sid, tid, "engineer", "ollama", "qwen3:4b", 100, 50, 0.0))
    usage = asyncio.run(store.get_usage_summary(sid))
    assert usage["total_tokens"] == 150

    order: list[str] = []

    async def exec_node(node: TaskNode, deps: dict[str, str]) -> str:
        order.append(node.id)
        return f"done:{node.id}"

    graph = TaskGraph(
        [
            TaskNode(id="a", role="researcher", title="A", description="A"),
            TaskNode(id="b", role="engineer", title="B", description="B", dependencies=["a"]),
            TaskNode(id="c", role="docs", title="C", description="C", dependencies=["a"]),
        ]
    )
    asyncio.run(TaskScheduler(max_parallel=2).run(graph, exec_node))
    assert order[0] == "a"
    assert set(order[1:]) == {"b", "c"}
    assert all(n.status == TaskStatus.DONE for n in graph.nodes.values())


def test_orchestrator_and_slash_commands(tmp_path: Path) -> None:
    call_count = {"n": 0}

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/chat":
            call_count["n"] += 1
            if call_count["n"] == 1:
                content = '```json\n[{"id":"t1","role":"engineer","title":"Create file","description":"Write app.py","dependencies":[],"owned_paths":["app.py"]}]\n```'
                return httpx.Response(200, json={"message": {"content": content}, "prompt_eval_count": 10, "eval_count": 10})
            if call_count["n"] == 2:
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "content": "",
                            "tool_calls": [{"function": {"name": "write_file", "arguments": {"path": "app.py", "content": "print('azerox')\n"}}}],
                        },
                        "prompt_eval_count": 10,
                        "eval_count": 10,
                    },
                )
            return httpx.Response(200, json={"message": {"content": "Created app.py."}, "prompt_eval_count": 5, "eval_count": 5})
        return httpx.Response(404)

    app = AzeroxApp(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        mode_override=ExecutionMode.AUTONOMOUS,
        transport=httpx.MockTransport(ollama_handler),
    )

    async def scenario() -> None:
        await app.initialize()
        assert await app.handle_input("/help") is True
        assert await app.handle_input("/init") is True
        assert (tmp_path / ".azerox.yaml").is_file()
        assert await app.handle_input("/agents") is True
        assert await app.handle_input("/agents search Red-Team") is True
        assert await app.handle_input("/agents enable 185") is True
        assert await app.handle_input("/agents model 185 qwen3:4b") is True
        assert await app.handle_input("/models") is True
        assert await app.handle_input("/models local") is True
        assert await app.handle_input("/models cloud") is True
        assert await app.handle_input("/models other") is True
        assert await app.handle_input("/status") is True
        assert await app.handle_input("/security") is True
        assert await app.handle_input("/doctor") is True
        assert await app.handle_input("Create app.py") is True
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == "print('azerox')\n"
        assert await app.handle_input("/diff") is True
        assert await app.handle_input("/grep azerox") is True
        assert await app.handle_input("/read app.py 1 5") is True
        assert await app.handle_input("/lint") is True
        assert await app.handle_input("/git status") is True
        assert await app.handle_input("/export session_report.md") is True
        assert (tmp_path / "session_report.md").is_file()
        assert await app.handle_input("/undo") is True  # reverts export
        assert await app.handle_input("/undo") is True  # reverts app.py
        assert not (tmp_path / "app.py").exists()
        assert await app.handle_input("/usage") is True
        assert await app.handle_input("/history") is True
        assert await app.handle_input("/mode plan") is True
        assert app.config.execution_mode == ExecutionMode.PLAN
        assert await app.handle_input("/theme") is True
        assert await app.handle_input("/exit") is False

    asyncio.run(scenario())


def test_red_ui_and_completer(tmp_path: Path) -> None:
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document
    from azerox.app import SLASH_COMMANDS
    from azerox.config.models import AzeroxConfig
    from azerox.ui.terminal import SlashCommandCompleter, TerminalUI

    ui = TerminalUI()
    ui.print_banner(AzeroxConfig(), tmp_path)
    ui.print_step_checklist([("planner", "Plan task", "done"), ("engineer", "Write code", "running")])

    comp = SlashCommandCompleter(SLASH_COMMANDS)
    matches = [c.text for c in comp.get_completions(Document("/se"), CompleteEvent())]
    assert "/security" in matches


def test_agent_catalog_200_complete() -> None:
    from azerox.agents.catalog import AGENT_CATALOG, resolve_agent_profile, search_agent_catalog

    assert len(AGENT_CATALOG) == 200
    assert AGENT_CATALOG[0].id == 1 and AGENT_CATALOG[0].name == "Simple Reflex Agent"
    assert AGENT_CATALOG[-1].id == 200 and AGENT_CATALOG[-1].name == "Phishing Detection Agent"
    assert resolve_agent_profile("185").name == "Authorized Red-Team Agent"
    assert len(search_agent_catalog("Cybersecurity")) >= 1


def test_realtime_step_progress_line_by_line(tmp_path: Path) -> None:
    import asyncio
    import io
    import httpx
    from rich.console import Console
    from azerox.app import AzeroxApp
    from azerox.ui.terminal import TerminalUI

    buf = io.StringIO()
    ui = TerminalUI(console=Console(file=buf, force_terminal=False))
    ui.print_step_checklist([("researcher", "Project Schedule Planning", "running")])
    ui.print_step_checklist([("researcher", "Project Schedule Planning", "done")])
    rendered = buf.getvalue()
    assert "Execution Plan" not in rendered
    assert "⟳" in rendered
    assert "✓" in rendered

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"content": "Schedule plan ready."}, "prompt_eval_count": 5, "eval_count": 5},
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
        calls: list[list[tuple[str, str, str]]] = []
        await app.orchestrator.execute_goal(
            "plan a schedule",
            session_id=app.session_id,
            on_checklist=calls.append,
        )
        assert len(calls) >= 2
        assert calls[0][0][2] == "running"
        assert calls[-1][0][2] == "done"

    asyncio.run(_run())


def test_analyzer_agent_registered_and_routed() -> None:
    from azerox.agents.roles import AnalyzerAgent, ROLE_AGENT_CLASSES
    from azerox.config.models import AgentRole, AzeroxConfig

    assert AgentRole.ANALYZER in ROLE_AGENT_CLASSES
    assert ROLE_AGENT_CLASSES[AgentRole.ANALYZER] is AnalyzerAgent
    cfg = AzeroxConfig()
    assert AgentRole.ANALYZER.value in cfg.agents


def test_prebuilt_13_stage_pipeline_roles_and_flow() -> None:
    from azerox.agents.pipeline import MultiStagePipeline
    from azerox.agents.roles import ROLE_AGENT_CLASSES
    from azerox.config.models import AgentRole
    from azerox.tasks.scheduler import TaskGraph, TaskNode, TaskStatus

    for role in AgentRole:
        if role != AgentRole.ORCHESTRATOR:
            assert role in ROLE_AGENT_CLASSES

    u = MultiStagePipeline.understand_input("Build a secure Python network monitoring app and test it")
    assert u.constraints
    opt = MultiStagePipeline.optimize_prompt(u, "Workspace: /tmp")
    assert "Objective:" in opt
    cls = MultiStagePipeline.classify_intent(u.cleaned_command)
    assert cls.category == "security"
    assert "engineer" in cls.recommended_roles
    assert "security" in cls.recommended_roles

    g = TaskGraph([TaskNode(id="t1", role="engineer", title="Build", description="Build", status=TaskStatus.DONE, result="ok")])
    v = MultiStagePipeline.verify_graph(g)
    assert v.meets_requirements is True


def test_activity_shows_only_agent_name(tmp_path: Path) -> None:
    import io
    from rich.console import Console
    from azerox.ui.terminal import TerminalUI

    buf = io.StringIO()
    ui = TerminalUI(console=Console(file=buf, force_terminal=False))
    ui.print_activity("planner")
    out = buf.getvalue()
    assert "planner" in out
    assert "Running on" not in out
    assert "Rate limited" not in out


def test_analyzer_runs_at_start_before_planner(tmp_path: Path) -> None:
    import asyncio
    import httpx
    from rich.console import Console
    from azerox.app import AzeroxApp
    from azerox.ui.terminal import TerminalUI

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"content": "Analysis and result."}, "prompt_eval_count": 3, "eval_count": 3},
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
        seen_roles: list[str] = []

        def _capture(role: str, _msg: str) -> None:
            r = role.lower()
            if not seen_roles or seen_roles[-1] != r:
                seen_roles.append(r)

        await app.orchestrator.execute_goal(
            "analyze this project",
            session_id=app.session_id,
            on_activity=_capture,
        )
        assert seen_roles[0] == "analyzer"
        assert "planner" in seen_roles

    asyncio.run(_run())


def test_auto_provider_redirects_on_failure(tmp_path: Path) -> None:
    import asyncio
    import httpx
    from rich.console import Console
    from azerox.app import AzeroxApp
    from azerox.ui.terminal import TerminalUI

    def handler(request: httpx.Request) -> httpx.Response:
        if "openai.com" in str(request.url):
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"content": "Recovered via ollama."}, "prompt_eval_count": 4, "eval_count": 4},
            )
        return httpx.Response(404)

    app = AzeroxApp(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        provider_override="auto",
        model_override="auto",
        ui=TerminalUI(console=Console(quiet=True)),
        transport=httpx.MockTransport(handler),
    )

    async def _run() -> None:
        app.vault.set_key("openai", "sk-test-123456")
        app._refresh_gateway()
        await app.initialize()
        report = await app.orchestrator.execute_goal("hi", session_id=app.session_id)
        assert report.success is True
        assert "Recovered via ollama." in report.summary

    asyncio.run(_run())


def test_pipeline_monitor_renders_pipeline_and_agent_events() -> None:
    import io
    from rich.console import Console
    from azerox.ui.terminal import PipelineMonitor

    mon = PipelineMonitor()
    mon.set_stage("ANALYZER", "Task understood", "done")
    mon.set_stage("PLANNER", "Execution plan generated", "done")
    mon.set_stage("RESEARCHER", "Finding mode definitions", "running", attempt=2)
    mon.set_stage("VERIFIER", "Waiting for research", "pending")
    mon.add_event("analyzer", "Task classified")
    mon.add_event("planner", "3 subtasks created")
    mon.add_event("researcher", "Retrying with updated strategy")

    buf = io.StringIO()
    Console(file=buf, width=90, force_terminal=False).print(mon.render())
    out = buf.getvalue()
    assert "PIPELINE" in out
    assert "AGENT EVENTS" in out
    assert "ANALYZER" in out
    assert "[attempt 2]" in out
    assert "Task classified" in out
    assert "Retrying with updated strategy" in out


def test_per_call_timeout_fails_over_to_next_provider(tmp_path: Path) -> None:
    import asyncio
    import httpx
    from rich.console import Console
    from azerox.agents.base import BaseAgent
    from azerox.config.models import AgentRole
    from azerox.app import AzeroxApp
    from azerox.ui.terminal import TerminalUI

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"content": "Fast fallback reply."}, "prompt_eval_count": 3, "eval_count": 3},
            )
        return httpx.Response(404)

    app = AzeroxApp(
        workspace=tmp_path,
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        provider_override="auto",
        model_override="auto",
        ui=TerminalUI(console=Console(quiet=True)),
        transport=httpx.MockTransport(handler),
    )

    async def _run() -> None:
        app.vault.set_key("openai", "sk-test-123456")
        app._refresh_gateway()
        await app.initialize()
        openai_prov = app.registry.get("openai")
        assert openai_prov is not None

        async def _slow_generate(*args, **kwargs):
            await asyncio.sleep(5)

        openai_prov.generate = _slow_generate  # type: ignore[method-assign]
        agent = BaseAgent(app.router, app.toolbox, timeout_seconds=1)
        agent.role = AgentRole.RESEARCHER
        res = await agent.run("check status")
        assert res.success is True
        assert res.provider == "ollama"
        assert "Fast fallback reply." in res.output

    asyncio.run(_run())


def test_cli_help_and_version() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_main, ["--help"])
    assert res.exit_code == 0
    assert "Azerox CLI" in res.output


def test_agent_timeout_default_and_v1_migration(tmp_path: Path) -> None:
    from azerox.agents.base import _compact_history_messages, _truncate_tool_output
    from azerox.config.models import AgentConfig, AzeroxConfig
    from azerox.config.settings import load_config
    from azerox.providers.base import ChatMessage

    assert AgentConfig().timeout_seconds == 600
    assert AgentConfig().max_tokens == 2048
    assert AzeroxConfig().agents["engineer"].timeout_seconds == 600
    assert AzeroxConfig().agents["engineer"].max_tokens == 2048

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "config.yaml").write_text(
        "config_version: 1\n"
        "agents:\n"
        "  engineer:\n"
        "    timeout_seconds: 120\n"
        "    max_tokens: 4096\n"
        "  planner:\n"
        "    timeout_seconds: 240\n"
        "    max_tokens: 8192\n",
        encoding="utf-8",
    )
    migrated = load_config(config_dir=cfg_dir)
    assert migrated.config_version == 3
    assert migrated.agents["engineer"].timeout_seconds == 600
    assert migrated.agents["engineer"].max_tokens == 2048
    assert migrated.agents["planner"].timeout_seconds == 240
    assert migrated.agents["planner"].max_tokens == 8192

    (cfg_dir / "config.yaml").write_text(
        "config_version: 3\n"
        "agents:\n"
        "  engineer:\n"
        "    timeout_seconds: 120\n"
        "    max_tokens: 4096\n",
        encoding="utf-8",
    )
    explicit = load_config(config_dir=cfg_dir)
    assert explicit.agents["engineer"].timeout_seconds == 120
    assert explicit.agents["engineer"].max_tokens == 4096

    truncated = _truncate_tool_output("HEAD-" + ("x" * 2500) + "-TAIL", limit=2000)
    assert len(truncated) <= 2020
    assert truncated.startswith("HEAD-")
    assert truncated.endswith("-TAIL")

    msgs = [
        ChatMessage(role="user", content="task"),
        ChatMessage(role="tool", content="A" * 500, tool_call_id="1", name="read_file"),
        ChatMessage(role="tool", content="B" * 500, tool_call_id="2", name="read_file"),
        ChatMessage(role="tool", content="C" * 500, tool_call_id="3", name="read_file"),
    ]
    compacted = _compact_history_messages(msgs, keep_recent_tools=2)
    assert compacted[1].content.endswith("...[compacted]")
    assert len(compacted[2].content) == 500
    assert len(compacted[3].content) == 500


def test_run_prompt_requires_setup_when_no_providers_configured(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import AsyncMock, patch
    from rich.console import Console
    from azerox.providers.base import ProviderHealth
    from azerox.ui.terminal import TerminalUI

    for env_var in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(env_var, raising=False)

    async def _run() -> None:
        buf = Console(record=True, width=120)
        ui = TerminalUI(console=buf)
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        ollama_prov = app.registry.get("ollama")
        assert ollama_prov is not None
        with (
            patch.object(ollama_prov, "health_check", AsyncMock(return_value=ProviderHealth(provider="ollama", healthy=False, message="offline"))),
            patch.object(app.orchestrator, "execute_goal", AsyncMock()) as mocked_orch,
        ):
            await app.handle_input("hello")
        mocked_orch.assert_not_called()
        out = buf.export_text()
        assert "/setup" in out
        assert "Cannot connect" not in out

    asyncio.run(_run())
