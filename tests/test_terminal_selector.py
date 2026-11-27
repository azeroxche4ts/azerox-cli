"""Tests for Antigravity-style interactive terminal list selectors."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

from rich.console import Console

from azerox.app import AzeroxApp
from azerox.config.models import ExecutionMode
from azerox.ui.terminal import TerminalUI


def test_select_option_returns_none_when_non_interactive(monkeypatch) -> None:
    ui = TerminalUI(console=Console(quiet=True))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    result = asyncio.run(
        ui.select_option(
            "Select Mode",
            [("plan", "PLAN", "Read-only"), ("assisted", "ASSISTED", "Default")],
            current="assisted",
        )
    )
    assert result is None


def test_interactive_selectors_for_mode_provider_models_keys(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        # /mode interactive selection
        ui.select_option = AsyncMock(return_value="autonomous")  # type: ignore[method-assign]
        assert await app.handle_input("/mode") is True
        assert app.config.execution_mode == ExecutionMode.AUTONOMOUS

        # /provider interactive selection
        ui.select_option = AsyncMock(return_value="gemini")  # type: ignore[method-assign]
        assert await app.handle_input("/provider") is True
        assert app.config.default_provider == "gemini"

        # /models interactive selection
        ui.select_option = AsyncMock(return_value="openai::gpt-4o-mini")  # type: ignore[method-assign]
        assert await app.handle_input("/models") is True
        assert app.config.default_provider == "openai"
        assert app.config.default_model == "gpt-4o-mini"

        # /keys interactive selection -> list
        ui.select_option = AsyncMock(return_value="list")  # type: ignore[method-assign]
        assert await app.handle_input("/keys") is True

    asyncio.run(_run())
