"""Tests for single Ctrl+C task abort and double Ctrl+C exit behavior."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

from rich.console import Console

from azerox.app import AzeroxApp
from azerox.ui.terminal import TerminalUI


def test_single_ctrl_c_aborts_running_task(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()

        async def _slow_goal(*args, **kwargs):
            await asyncio.sleep(5)

        app.orchestrator.execute_goal = _slow_goal  # type: ignore[method-assign]
        task = asyncio.create_task(app.run_prompt("long running task"))
        await asyncio.sleep(0.05)
        task.cancel()
        await task  # Should return cleanly after aborting

    asyncio.run(_run())


def test_double_ctrl_c_exits_repl(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()

        prompt_mock = AsyncMock(side_effect=[KeyboardInterrupt(), KeyboardInterrupt()])
        with patch("azerox.app.PromptSession.prompt_async", prompt_mock):
            await app.repl()

        assert prompt_mock.await_count == 2

    asyncio.run(_run())


def test_concurrent_task_queue_allows_typing_next_task(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()

        executed: list[str] = []

        async def _fake_run_prompt(prompt: str) -> None:
            await asyncio.sleep(0.05)
            executed.append(prompt)

        app.run_prompt = _fake_run_prompt  # type: ignore[method-assign]

        async def _delayed_exit():
            await asyncio.sleep(0.2)
            return "/exit"

        calls = iter(["first task", "second task"])

        async def _prompt_side_effect(*args, **kwargs):
            try:
                return next(calls)
            except StopIteration:
                return await _delayed_exit()

        with patch("azerox.app.PromptSession.prompt_async", side_effect=_prompt_side_effect):
            await app.repl()

        assert executed == ["first task", "second task"]

    asyncio.run(_run())


def test_clear_stops_running_and_queued_tasks_in_repl(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        old_session_id = app.session_id

        started = asyncio.Event()
        cancelled = asyncio.Event()
        ran_prompts: list[str] = []

        async def _slow_goal(prompt: str, **kwargs):
            ran_prompts.append(prompt)
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        app.orchestrator.execute_goal = _slow_goal  # type: ignore[method-assign]

        async def _prompt_side_effect(*args, **kwargs):
            step = _prompt_side_effect.calls
            _prompt_side_effect.calls += 1
            if step == 0:
                return "running task"
            if step == 1:
                await started.wait()
                return "queued task"
            if step == 2:
                return "/clear"
            await asyncio.sleep(0.05)
            return "/exit"

        _prompt_side_effect.calls = 0

        with patch("azerox.app.PromptSession.prompt_async", side_effect=_prompt_side_effect):
            await app.repl()

        assert cancelled.is_set()
        assert ran_prompts == ["running task"]
        assert app.orchestrator.history == []
        assert app.session_id != old_session_id

    asyncio.run(_run())


def test_clear_stops_direct_active_task(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()

        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def _slow_goal(*args, **kwargs):
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        app.orchestrator.execute_goal = _slow_goal  # type: ignore[method-assign]
        task = asyncio.create_task(app.run_prompt("direct task"))
        await started.wait()

        assert await app.handle_input("/clear") is True
        await task
        assert cancelled.is_set()

    asyncio.run(_run())


def test_terminal_ui_clear_erases_screen_before_scrollback() -> None:
    import io
    from unittest.mock import patch

    class _FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    fake_tty = _FakeTTY()
    ui = TerminalUI(console=Console(file=fake_tty))
    with patch("sys.__stdout__", fake_tty):
        ui.clear()

    out = fake_tty.getvalue()
    assert "\x1b[2J" in out
    assert "\x1b[3J" in out
    assert out.index("\x1b[2J") < out.index("\x1b[3J")
