"""Tests for automatic GitHub self-updater."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from azerox.cli import main as cli_main
from azerox.updater import check_and_apply_update


def test_updater_disabled_by_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AZEROX_NO_AUTO_UPDATE", "1")
    res = check_and_apply_update(config_dir=tmp_path)
    assert res.status == "disabled"
    assert not res.updated


def test_updater_offline_returns_gracefully(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AZEROX_NO_AUTO_UPDATE", raising=False)
    monkeypatch.delenv("AZEROX_UPDATED_REEXEC", raising=False)
    with patch("azerox.updater._get_remote_head", return_value=None):
        res = check_and_apply_update(config_dir=tmp_path)
    assert res.status == "offline"
    assert not res.updated


def test_updater_editable_up_to_date(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AZEROX_NO_AUTO_UPDATE", raising=False)
    monkeypatch.delenv("AZEROX_UPDATED_REEXEC", raising=False)
    sha = "a" * 40
    with (
        patch("azerox.updater._get_remote_head", return_value=sha),
        patch("azerox.updater.find_editable_repo_root", return_value=tmp_path),
        patch("azerox.updater._get_local_git_head", return_value=sha),
    ):
        res = check_and_apply_update(config_dir=tmp_path)
    assert res.status == "up_to_date"
    assert not res.updated


def test_updater_editable_skips_dirty_repo(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AZEROX_NO_AUTO_UPDATE", raising=False)
    monkeypatch.delenv("AZEROX_UPDATED_REEXEC", raising=False)
    with (
        patch("azerox.updater._get_remote_head", return_value="b" * 40),
        patch("azerox.updater.find_editable_repo_root", return_value=tmp_path),
        patch("azerox.updater._get_local_git_head", return_value="a" * 40),
        patch("azerox.updater._is_git_repo_clean", return_value=False),
    ):
        res = check_and_apply_update(config_dir=tmp_path)
    assert res.status == "dirty"
    assert not res.updated


def test_updater_editable_pulls_and_updates_state(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AZEROX_NO_AUTO_UPDATE", raising=False)
    monkeypatch.delenv("AZEROX_UPDATED_REEXEC", raising=False)
    old_sha = "a" * 40
    new_sha = "b" * 40

    class FakeProc:
        returncode = 0
        stdout = "Updating\n"
        stderr = ""

    with (
        patch("azerox.updater._get_remote_head", return_value=new_sha),
        patch("azerox.updater.find_editable_repo_root", return_value=tmp_path),
        patch("azerox.updater._get_local_git_head", side_effect=[old_sha, new_sha]),
        patch("azerox.updater._is_git_repo_clean", return_value=True),
        patch("azerox.updater._run_subprocess", return_value=FakeProc()),
        patch("azerox.updater._pyproject_changed", return_value=False),
    ):
        res = check_and_apply_update(config_dir=tmp_path)

    assert res.status == "updated"
    assert res.updated is True
    state = json.loads((tmp_path / "update_state.json").read_text(encoding="utf-8"))
    assert state["installed_sha"] == new_sha


def test_updater_non_editable_pip_upgrade(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AZEROX_NO_AUTO_UPDATE", raising=False)
    monkeypatch.delenv("AZEROX_UPDATED_REEXEC", raising=False)
    new_sha = "c" * 40

    class FakeProc:
        returncode = 0
        stdout = "Successfully installed azerox\n"
        stderr = ""

    with (
        patch("azerox.updater._get_remote_head", return_value=new_sha),
        patch("azerox.updater.find_editable_repo_root", return_value=None),
        patch("azerox.updater._run_subprocess", return_value=FakeProc()) as mocked_run,
    ):
        res = check_and_apply_update(config_dir=tmp_path)

    assert res.status == "updated"
    assert res.updated is True
    called_cmd = mocked_run.call_args[0][0]
    assert "pip" in called_cmd
    assert "--upgrade" in called_cmd


def test_cli_update_flag(tmp_path: Path) -> None:
    from azerox.updater import UpdateResult

    runner = CliRunner()
    with patch(
        "azerox.cli.check_and_apply_update",
        return_value=UpdateResult(status="up_to_date", message="Already up to date (08ea600)."),
    ):
        result = runner.invoke(cli_main, ["--update"])
    assert result.exit_code == 0
    assert "Already up to date" in result.output
