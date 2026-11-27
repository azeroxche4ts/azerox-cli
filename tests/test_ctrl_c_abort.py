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
