from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from azerox.config.models import ExecutionMode
from azerox.security.permissions import RiskLevel, classify_command_risk
from azerox.tools.approvals import ApprovalManager
from azerox.tools.shell import run_command_async
from azerox.tools.toolbox import Toolbox
from azerox.workspace.patches import PatchManager, WorkspaceBoundaryError, resolve_workspace_path
from azerox.workspace.scanner import WorkspaceScanner


def test_workspace_gitignore_and_boundary(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("ignored.txt\nsecret_dir/\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("skip me", encoding="utf-8")
    (tmp_path / "secret_dir").mkdir()
    (tmp_path / "secret_dir" / "key.txt").write_text("nope", encoding="utf-8")

    scanner = WorkspaceScanner(tmp_path)
    files = [p.name for p in scanner.list_files()]
    assert "app.py" in files
    assert "ignored.txt" not in files
    assert "key.txt" not in files

    syms = scanner.search_symbols("hello")
    assert len(syms) == 1 and syms[0].name == "hello"

    with pytest.raises(WorkspaceBoundaryError):
        resolve_workspace_path(tmp_path, "../../etc/passwd")


def test_patch_manager_diff_conflict_and_undo(tmp_path: Path) -> None:
    pm = PatchManager(tmp_path)
    pm.write_file("hello.py", "x = 1\n")
    change = pm.edit_file("hello.py", "x = 1", "x = 2")
    assert "-x = 1" in change.diff
    assert "+x = 2" in change.diff

    with pytest.raises(ValueError):
        pm.edit_file("hello.py", "nonexistent", "y = 3")

    pm.undo_last()
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x = 1\n"
    pm.undo_last()
    assert not (tmp_path / "hello.py").exists()


def test_shell_timeout_and_risk_classification(tmp_path: Path) -> None:
    risk, _ = classify_command_risk("sudo rm -rf /")
    assert risk == RiskLevel.CRITICAL

    res = asyncio.run(run_command_async(["python3", "-c", "import time; time.sleep(2)"], tmp_path, timeout_seconds=1))
    assert res.timed_out is True

    approvals = ApprovalManager(mode=ExecutionMode.PLAN)
    tb = Toolbox(tmp_path, approvals, PatchManager(tmp_path), WorkspaceScanner(tmp_path))
    blocked = asyncio.run(tb.execute("write_file", {"path": "a.txt", "content": "hi"}))
    assert blocked.ok is False
    assert "PLAN mode" in blocked.error

    summary_res = asyncio.run(tb.execute("project_summary", {}))
    assert summary_res.ok is True
    assert "Root:" in summary_res.output

    sec_res = asyncio.run(tb.execute("security_scan", {}))
    assert sec_res.ok is True
    assert "Scanned" in sec_res.output

    # Parallel file ownership conflict check
    pm2 = PatchManager(tmp_path)
    pm2.claim_path("shared.py", "engineer_1")
    with pytest.raises(WorkspaceBoundaryError):
        pm2.write_file("shared.py", "x = 1\n", owner="engineer_2")

    # SSRF guard on fetch_url
    ssrf_res = asyncio.run(tb.execute("fetch_url", {"url": "http://169.254.169.254/latest/meta-data/"}))
    assert ssrf_res.ok is False
    assert "Blocked" in ssrf_res.error


def test_autonomous_mode_allows_outside_workspace_paths(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    outside = tmp_path / "outside.html"
    outside.write_text("<h1>Old</h1>", encoding="utf-8")

    # ASSISTED mode blocks outside paths
    assisted_tb = Toolbox(ws, ApprovalManager(mode=ExecutionMode.ASSISTED), PatchManager(ws), WorkspaceScanner(ws))
    blocked = asyncio.run(assisted_tb.execute("read_file", {"path": str(outside)}))
    assert blocked.ok is False

    # AUTONOMOUS mode allows reading, editing, and writing outside workspace
    auto_tb = Toolbox(ws, ApprovalManager(mode=ExecutionMode.AUTONOMOUS), PatchManager(ws), WorkspaceScanner(ws))
    r = asyncio.run(auto_tb.execute("read_file", {"path": str(outside)}))
    assert r.ok is True and "Old" in r.output
    e = asyncio.run(auto_tb.execute("edit_file", {"path": str(outside), "target": "Old", "replacement": "New"}))
    assert e.ok is True
    assert outside.read_text(encoding="utf-8") == "<h1>New</h1>"
