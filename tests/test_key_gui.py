"""Tests for graphical API key setup helpers and CLI/slash-command wiring."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from azerox.cli import main
from azerox.config.secrets import SecretVault
from azerox.ui.key_gui import _provider_status_text


def test_provider_status_text_vault_and_env(tmp_path: Path, monkeypatch) -> None:
    vault = SecretVault(config_dir=tmp_path)
    text, _ = _provider_status_text(vault, "gemini", "GOOGLE_API_KEY")
    assert text == "Not configured"

    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyExampleKey123456")
    text_env, _ = _provider_status_text(vault, "gemini", "GOOGLE_API_KEY")
    assert "Loaded from GOOGLE_API_KEY" in text_env

    vault.set_key("gemini", "AIzaSyVaultSecret9999")
    text_vault, _ = _provider_status_text(vault, "gemini", "GOOGLE_API_KEY")
    assert "Saved in vault" in text_vault


def test_cli_setup_invokes_gui() -> None:
    runner = CliRunner()
    with patch("azerox.cli.launch_key_setup_gui", return_value=False) as mocked:
        result = runner.invoke(main, ["--setup"])
    assert result.exit_code == 0
    mocked.assert_called_once()


def test_classify_provider_tier() -> None:
    from azerox.ui.key_gui import classify_provider_tier

    assert classify_provider_tier("openai") == "PAID"
    assert classify_provider_tier("anthropic") == "PAID"
    assert classify_provider_tier("gemini") == "FREE"
    assert classify_provider_tier("groq") == "FREE"
    assert classify_provider_tier("openai_compatible") == "CUSTOM"
    assert classify_provider_tier("ollama") == "LOCAL"
