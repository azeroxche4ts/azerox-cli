"""Automatic GitHub self-updater for AZEROX CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from azerox.config.models import default_config_dir

GITHUB_REPO_URL = "https://github.com/azeroxche4ts/azerox-cli.git"
DEFAULT_BRANCH = "main"
CHECK_TIMEOUT_SECONDS = 4
UPDATE_TIMEOUT_SECONDS = 90
UPDATE_STATE_FILENAME = "update_state.json"


@dataclass(frozen=True)
class UpdateResult:
    """Outcome of a GitHub update check/apply operation."""

    status: str  # "up_to_date", "updated", "offline", "dirty", "disabled", "error"
    updated: bool = False
    local_sha: str | None = None
    remote_sha: str | None = None
    message: str = ""


def find_editable_repo_root() -> Path | None:
    """Return the repository root when running from an editable git checkout."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / ".git").exists() and (candidate / "pyproject.toml").is_file():
        return candidate
    return None


def _run_subprocess(
    args: list[str],
    *,
    cwd: Path | None = None,
    timeout: int = CHECK_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _get_local_git_head(repo_root: Path) -> str | None:
    try:
        proc = _run_subprocess(["git", "rev-parse", "HEAD"], cwd=repo_root)
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha or None


def _is_git_repo_clean(repo_root: Path) -> bool:
    try:
        proc = _run_subprocess(["git", "status", "--porcelain"], cwd=repo_root)
    except Exception:
        return False
    return proc.returncode == 0 and not proc.stdout.strip()


def _get_remote_head(
    repo_url: str = GITHUB_REPO_URL,
    branch: str = DEFAULT_BRANCH,
    *,
    timeout: int = CHECK_TIMEOUT_SECONDS,
) -> str | None:
    try:
        proc = _run_subprocess(
            ["git", "ls-remote", repo_url, f"refs/heads/{branch}"],
            timeout=timeout,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first_line = proc.stdout.strip().splitlines()[0]
    sha = first_line.split()[0].strip()
    return sha or None


def _load_update_state(config_dir: Path) -> dict[str, Any]:
    path = config_dir / UPDATE_STATE_FILENAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_update_state(config_dir: Path, state: dict[str, Any]) -> None:
    try:
        config_dir.mkdir(parents=True, exist_ok=True)
        path = config_dir / UPDATE_STATE_FILENAME
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception:
        pass


def _pyproject_changed(repo_root: Path, old_sha: str, new_sha: str) -> bool:
    try:
        proc = _run_subprocess(
            ["git", "diff", "--name-only", old_sha, new_sha],
            cwd=repo_root,
        )
    except Exception:
        return False
    if proc.returncode != 0:
        return False
    return "pyproject.toml" in proc.stdout.splitlines()


def _reinstall_editable(repo_root: Path) -> None:
    proc = _run_subprocess(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-build-isolation",
            "--no-deps",
            "-e",
            str(repo_root),
        ],
        timeout=UPDATE_TIMEOUT_SECONDS,
    )
    if proc.returncode != 0:
        _run_subprocess(
            [sys.executable, "-m", "pip", "install", "-e", str(repo_root)],
            timeout=UPDATE_TIMEOUT_SECONDS,
        )


def check_and_apply_update(
    *,
    config_dir: Path | None = None,
    force: bool = False,
    repo_url: str = GITHUB_REPO_URL,
    branch: str = DEFAULT_BRANCH,
) -> UpdateResult:
    """Check GitHub for newer commits on `main` and automatically apply updates."""
    if not force:
        if os.environ.get("AZEROX_NO_AUTO_UPDATE") == "1":
            return UpdateResult(status="disabled", message="Auto-update disabled by AZEROX_NO_AUTO_UPDATE.")
        if os.environ.get("AZEROX_UPDATED_REEXEC") == "1":
            return UpdateResult(status="up_to_date", message="Already restarted after update.")

    cfg_dir = config_dir or default_config_dir()
    remote_sha = _get_remote_head(repo_url=repo_url, branch=branch)
    if not remote_sha:
        return UpdateResult(status="offline", message="Unable to reach GitHub for update check.")

    repo_root = find_editable_repo_root()
    if repo_root is not None:
        local_sha = _get_local_git_head(repo_root)
        if local_sha == remote_sha:
            return UpdateResult(
                status="up_to_date",
                local_sha=local_sha,
                remote_sha=remote_sha,
                message=f"Already up to date ({remote_sha[:7]}).",
            )
        if not _is_git_repo_clean(repo_root):
            return UpdateResult(
                status="dirty",
                local_sha=local_sha,
                remote_sha=remote_sha,
                message="Local git checkout has uncommitted changes; skipping auto-update.",
            )
        try:
            pull_proc = _run_subprocess(
                ["git", "pull", "--ff-only", repo_url, branch],
                cwd=repo_root,
                timeout=UPDATE_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            return UpdateResult(
                status="error",
                local_sha=local_sha,
                remote_sha=remote_sha,
                message=f"Git pull failed: {exc}",
            )
        if pull_proc.returncode != 0:
            err = (pull_proc.stderr or pull_proc.stdout).strip()
            return UpdateResult(
                status="error",
                local_sha=local_sha,
                remote_sha=remote_sha,
                message=f"Git pull failed: {err}",
            )
        new_sha = _get_local_git_head(repo_root) or remote_sha
        if local_sha and _pyproject_changed(repo_root, local_sha, new_sha):
            _reinstall_editable(repo_root)
        _save_update_state(
            cfg_dir,
            {
                "installed_sha": new_sha,
                "last_checked_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        return UpdateResult(
            status="updated",
            updated=True,
            local_sha=local_sha,
            remote_sha=new_sha,
            message=f"Updated AZEROX from {(local_sha or 'unknown')[:7]} to {new_sha[:7]}.",
        )

    state = _load_update_state(cfg_dir)
    installed_sha = str(state.get("installed_sha") or "").strip() or None
    if installed_sha == remote_sha and not force:
        return UpdateResult(
            status="up_to_date",
            local_sha=installed_sha,
            remote_sha=remote_sha,
            message=f"Already up to date ({remote_sha[:7]}).",
        )

    try:
        pip_proc = _run_subprocess(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--no-input",
                f"git+{repo_url}@{branch}",
            ],
            timeout=UPDATE_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        return UpdateResult(
            status="error",
            local_sha=installed_sha,
            remote_sha=remote_sha,
            message=f"pip upgrade failed: {exc}",
        )
    if pip_proc.returncode != 0:
        err = (pip_proc.stderr or pip_proc.stdout).strip()
        return UpdateResult(
            status="error",
            local_sha=installed_sha,
            remote_sha=remote_sha,
            message=f"pip upgrade failed: {err}",
        )

    _save_update_state(
        cfg_dir,
        {
            "installed_sha": remote_sha,
            "last_checked_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return UpdateResult(
        status="updated",
        updated=True,
        local_sha=installed_sha,
        remote_sha=remote_sha,
        message=f"Updated AZEROX to {remote_sha[:7]}.",
    )


def reexec_current_process() -> None:
    """Restart the current CLI process so newly updated code is loaded."""
    env = dict(os.environ)
    env["AZEROX_UPDATED_REEXEC"] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], env)
