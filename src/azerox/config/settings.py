"""YAML settings loader, migration, and atomic persistence."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from azerox.config.models import AzeroxConfig, default_config_dir

GLOBAL_CONFIG_NAME = "config.yaml"
PROJECT_CONFIG_NAME = ".azerox.yaml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def migrate_config_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Migrate older config schemas forward cleanly."""
    data = dict(raw)
    version = int(data.get("config_version", 1))
    if version < 3:
        agents = data.get("agents")
        if isinstance(agents, dict):
            migrated_agents: dict[str, Any] = {}
            for role, cfg in agents.items():
                if isinstance(cfg, dict):
                    updated = dict(cfg)
                    if version < 2 and updated.get("timeout_seconds") == 120:
                        updated["timeout_seconds"] = 600
                    if updated.get("max_tokens") == 4096:
                        updated["max_tokens"] = 2048
                    migrated_agents[role] = updated
                else:
                    migrated_agents[role] = cfg
            data["agents"] = migrated_agents
        data["config_version"] = 3
    if data.get("token_budget") == 250_000:
        data["token_budget"] = 0
    providers = data.get("providers")
    if isinstance(providers, dict) and "auto" in providers:
        cleaned = dict(providers)
        cleaned.pop("auto", None)
        data["providers"] = cleaned
    return data


def get_global_config_path(config_dir: Path | None = None) -> Path:
    base = config_dir or default_config_dir()
    return base / GLOBAL_CONFIG_NAME


def load_config(
    workspace: Path | None = None,
    config_dir: Path | None = None,
) -> AzeroxConfig:
    """Load global config merged with optional workspace `.azerox.yaml`."""
    merged: dict[str, Any] = {}
    global_path = get_global_config_path(config_dir)
    if global_path.is_file():
        raw = yaml.safe_load(global_path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            merged = _deep_merge(merged, migrate_config_dict(raw))

    if workspace is not None:
        proj_path = workspace / PROJECT_CONFIG_NAME
        if proj_path.is_file():
            raw_proj = yaml.safe_load(proj_path.read_text(encoding="utf-8")) or {}
            if isinstance(raw_proj, dict):
                merged = _deep_merge(merged, migrate_config_dict(raw_proj))

    return AzeroxConfig.model_validate(merged)


def save_config(
    config: AzeroxConfig,
    path: Path | None = None,
    config_dir: Path | None = None,
) -> Path:
    """Persist non-secret configuration atomically with restrictive permissions."""
    target = path or get_global_config_path(config_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".yaml.tmp")
    payload = yaml.safe_dump(config.export_safe_dict(), sort_keys=False)
    tmp_path.write_text(payload, encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
    tmp_path.replace(target)
    return target
