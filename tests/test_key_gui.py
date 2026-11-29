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
    assert classify_provider_tier("cerebras") == "PAID"
    assert classify_provider_tier("gemini") == "FREE"
    assert classify_provider_tier("groq") == "FREE"
    assert classify_provider_tier("openai_compatible") == "CUSTOM"
    assert classify_provider_tier("ollama") == "LOCAL"
    assert classify_provider_tier("tavily") == "THIRD_PARTY"
    assert classify_provider_tier("github") == "THIRD_PARTY"
    assert classify_provider_tier("freellmapi") == "AGGREGATOR"
    assert classify_provider_tier("openrouter") == "AGGREGATOR"
    assert classify_provider_tier("fireworks") == "TRIAL"
    assert classify_provider_tier("azure_openai") == "ENTERPRISE"


def test_build_provider_catalog_includes_third_party_section(tmp_path: Path) -> None:
    from azerox.config.models import AzeroxConfig
    from azerox.ui.key_gui import CLASSIFICATION_DIMENSIONS, _build_provider_catalog

    cfg = AzeroxConfig()
    vault = SecretVault(config_dir=tmp_path)
    vault.set_key("stripe", "sk_test_thirdparty_123456")

    catalog = _build_provider_catalog(cfg, vault)
    groups_present = {p["g"] for p in catalog}
    assert {"free", "trial", "paid", "local", "aggregator", "enterprise", "third_party"}.issubset(groups_present)
    assert "access_plan" in CLASSIFICATION_DIMENSIONS
    assert "availability" in CLASSIFICATION_DIMENSIONS

    tp_items = {p["id"]: p for p in catalog if p["g"] == "third_party"}
    assert {"tavily", "serper", "brave_search", "exa", "firecrawl", "github", "huggingface", "stripe"}.issubset(
        tp_items.keys()
    )
    assert tp_items["tavily"]["service"] is True
    assert tp_items["stripe"]["service"] is True
    assert tp_items["stripe"]["added"] is True

    fl_items = [p for p in catalog if p["id"] == "freellmapi"]
    assert len(fl_items) == 1
    assert fl_items[0]["g"] == "aggregator"
    assert fl_items[0]["url"] == "http://localhost:3001/v1"
    assert fl_items[0]["model"] == "auto"
    assert "auto:fast" in fl_items[0]["models"]
