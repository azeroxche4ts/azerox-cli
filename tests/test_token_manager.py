"""Tests for AZEROX Token Manager (per-AI usage breakdown, budgets, reset)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rich.console import Console

from azerox.app import AzeroxApp
from azerox.tasks.persistence import StateStore
from azerox.ui.terminal import TerminalUI


def test_usage_by_provider_and_reset(tmp_path: Path) -> None:
    async def _run() -> None:
        store = StateStore(db_path=tmp_path / "azerox.db")
        await store.initialize()
        sid = await store.create_session(str(tmp_path), "assisted", "gemini", "gemini-2.5-flash")
        tid = await store.create_task(sid, "Multi-AI", "Run task")

        await store.record_usage(sid, tid, "researcher", "gemini", "gemini-2.5-flash", 100, 50, 0.0001)
        await store.record_usage(sid, tid, "engineer", "openai", "gpt-4o-mini", 200, 120, 0.0005)
        await store.record_usage(sid, tid, "reviewer", "anthropic", "claude-3-5-sonnet-latest", 150, 80, 0.0012)

        by_ai = await store.get_usage_by_provider(sid)
        assert len(by_ai) == 3
        assert by_ai[0]["provider"] == "openai"
        assert by_ai[0]["total_tokens"] == 320
        assert {r["provider"] for r in by_ai} == {"gemini", "openai", "anthropic"}

        deleted = await store.reset_usage(sid)
        assert deleted == 3
        assert await store.get_usage_by_provider(sid) == []

    asyncio.run(_run())


def test_tokens_slash_commands(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        assert await app.handle_input("/tokens summary") is True
        assert await app.handle_input("/tokens session") is True
        assert await app.handle_input("/tokens budget 500000 12.5") is True
        assert app.config.token_budget == 500_000
        assert app.config.cost_budget_usd == 12.5
        assert await app.handle_input("/tokens current") is True
        assert await app.handle_input("/tokens prompt") is True
        assert await app.handle_input("/tokens context") is True
        assert await app.handle_input("/tokens estimate hello world") is True
        assert await app.handle_input("/tokens compare hello world") is True
        assert await app.handle_input("/tokens breakdown") is True
        assert await app.handle_input("/usage") is True
        assert await app.handle_input("/usage today") is True
        assert await app.handle_input("/usage providers") is True
        assert await app.handle_input("/usage agents") is True
        assert await app.handle_input("/usage costs") is True
        assert await app.handle_input("/usage limits") is True
        assert await app.handle_input("/usage history") is True

    asyncio.run(_run())


def test_usage_and_tokens_gui_invoked(tmp_path: Path) -> None:
    from unittest.mock import patch

    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        with patch("azerox.app.launch_usage_tokens_gui") as mocked:
            assert await app.handle_input("/usage gui") is True
            assert await app.handle_input("/tokens gui") is True
            assert mocked.call_count == 2
            assert mocked.call_args_list[0].kwargs["initial_tab"] == "usage"
            assert mocked.call_args_list[1].kwargs["initial_tab"] == "tokens"

    asyncio.run(_run())


def test_run_async_helper_works_inside_running_event_loop(tmp_path: Path) -> None:
    from azerox.ui.usage_gui import _run_async

    async def _run() -> None:
        store = StateStore(db_path=tmp_path / "azerox.db")
        await store.initialize()
        ov = _run_async(store.get_usage_summary(None))
        assert ov["total_tokens"] == 0

    asyncio.run(_run())
