"""Tests for Antigravity-style interactive terminal list selectors."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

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

        # /models filters to the selected/active provider
        captured_options: list[tuple[str, str, str]] = []

        async def _capture_select(title, options, current=None):
            captured_options.clear()
            captured_options.extend(options)
            return None

        ui.select_option = _capture_select  # type: ignore[method-assign]
        app.config.default_provider = "gemini"
        assert await app.handle_input("/models") is True
        assert captured_options
        assert all(opt[0].startswith("gemini::") for opt in captured_options)

        # When active provider is auto, /models only shows auto::auto (no other providers)
        app.config.default_provider = "auto"
        assert await app.handle_input("/models") is True
        assert [opt[0] for opt in captured_options] == ["auto::auto"]

        # /models <provider> filters to that specified provider
        assert await app.handle_input("/models anthropic") is True
        assert captured_options
        assert all(opt[0].startswith("anthropic::") for opt in captured_options)

        # /all-models lists all available models and switches provider + model on selection
        ui.select_option = AsyncMock(return_value="anthropic::claude-3-5-sonnet-latest")  # type: ignore[method-assign]
        assert await app.handle_input("/all-models") is True
        assert app.config.default_provider == "anthropic"
        assert app.config.default_model == "claude-3-5-sonnet-latest"

        # /provider auto sets provider=auto and model=auto and resolves automatically
        ui.select_option = AsyncMock(return_value="auto")  # type: ignore[method-assign]
        assert await app.handle_input("/provider") is True
        assert app.config.default_provider == "auto"
        assert app.config.default_model == "auto"
        auto_decision = app.router.resolve()
        assert auto_decision.provider_name != "auto"
        assert auto_decision.model != "auto"

        # /models includes <provider>::auto and resolves a real model for that provider
        ui.select_option = AsyncMock(return_value="gemini::auto")  # type: ignore[method-assign]
        assert await app.handle_input("/models gemini") is True
        assert app.config.default_provider == "gemini"
        assert app.config.default_model == "auto"

        # /key alias and /keys list split into PAID, FREE, CUSTOM, LOCAL
        assert await app.handle_input("/key list") is True

        # Without setup/keys (and offline Ollama), /all-models does not show unconfigured/offline models
        ui.select_option = _capture_select  # type: ignore[method-assign]
        with patch.object(app.registry.get("ollama"), "list_models", side_effect=RuntimeError("offline")):
            assert await app.handle_input("/all-models") is True
        assert [opt[0] for opt in captured_options] == ["auto::auto"]

    asyncio.run(_run())
