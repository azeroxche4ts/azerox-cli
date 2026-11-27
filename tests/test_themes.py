"""Tests for multi-color UI themes and /theme selection."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

from rich.console import Console

from azerox.app import AzeroxApp
from azerox.ui.terminal import UI_THEMES, TerminalUI


def test_theme_switching_and_persistence(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        assert ui.theme_variant == "crimson"

        # Direct /theme <name>
        assert await app.handle_input("/theme cyan") is True
        assert ui.theme_variant == "cyan"
        assert app.config.theme == "cyan"

        # Interactive /theme selector
        ui.select_option = AsyncMock(return_value="emerald")  # type: ignore[method-assign]
        assert await app.handle_input("/theme") is True
        assert ui.theme_variant == "emerald"
        assert app.config.theme == "emerald"
        assert len(UI_THEMES) >= 6

    asyncio.run(_run())
