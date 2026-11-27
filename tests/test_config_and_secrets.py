from __future__ import annotations

import os
import stat
from pathlib import Path

from azerox.config.models import AgentRole, AzeroxConfig, ExecutionMode
from azerox.config.secrets import SecretVault, mask_secret, redact_secrets
from azerox.config.settings import load_config, save_config


def test_config_roundtrip_and_migration(tmp_path: Path) -> None:
    cfg = AzeroxConfig(
        default_provider="openai",
        default_model="gpt-4o-mini",
        execution_mode=ExecutionMode.PLAN,
        max_parallel_agents=4,
    )
    cfg.agents[AgentRole.REVIEWER.value].model = "claude-3-5-sonnet-latest"
    save_config(cfg, config_dir=tmp_path)

    loaded = load_config(config_dir=tmp_path)
    assert loaded.default_provider == "openai"
    assert loaded.execution_mode == ExecutionMode.PLAN
    assert loaded.max_parallel_agents == 4
    assert loaded.agents["reviewer"].model == "claude-3-5-sonnet-latest"
    assert len(loaded.agents) == len(AgentRole)


def test_vault_encryption_permissions_and_env_fallback(tmp_path: Path, monkeypatch) -> None:
    vault = SecretVault(config_dir=tmp_path)
    vault.set_key("openai", "sk-test-1234567890abcdef")

    mode = stat.S_IMODE(os.stat(vault.vault_path).st_mode)
    assert mode == 0o600
    assert b"sk-test-1234567890abcdef" not in vault.vault_path.read_bytes()
    assert vault.get_key("openai") == "sk-test-1234567890abcdef"

    listed = vault.list_keys()
    assert listed[0]["masked_key"] == mask_secret("sk-test-1234567890abcdef")
    assert "1234567890" not in str(listed)

    assert vault.remove_key("openai") is True
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-9876543210abcdef")
    assert vault.get_key("openai") == "sk-env-9876543210abcdef"


def test_secret_redaction() -> None:
    raw = "Auth failed with Bearer abcdefghijklmnopqrstuvwxyz and sk-ant-api03-secretkey123456"
    cleaned = redact_secrets(raw, extra_secrets=["my-custom-secret-token"])
    assert "abcdefghijklmnopqrstuvwxyz" not in cleaned
    assert "secretkey123456" not in cleaned
    assert "[REDACTED]" in cleaned
