from __future__ import annotations

from pathlib import Path

from azerox.config.models import ExecutionMode
from azerox.security.audit import AuditLogger
from azerox.security.permissions import RiskLevel
from azerox.security.scanner_sec import SecurityScanner
from azerox.tools.approvals import ApprovalManager, ApprovalRequest


def test_approval_modes() -> None:
    plan_mgr = ApprovalManager(mode=ExecutionMode.PLAN)
    ok, _ = plan_mgr.check(ApprovalRequest("write_file", "a.py", RiskLevel.MEDIUM))
    assert ok is False

    auto_mgr = ApprovalManager(mode=ExecutionMode.AUTONOMOUS)
    ok_med, _ = auto_mgr.check(ApprovalRequest("write_file", "a.py", RiskLevel.MEDIUM))
    assert ok_med is True
    ok_crit, _ = auto_mgr.check(ApprovalRequest("run_command", "sudo apt install x", RiskLevel.CRITICAL))
    assert ok_crit is False


def test_security_scanner_and_audit_redaction(tmp_path: Path) -> None:
    (tmp_path / "vuln.py").write_text(
        "import subprocess\nsubprocess.run('ls', shell=True)\neval('1+1')\nAPI_KEY = 'sk-1234567890123456789012'\n",
        encoding="utf-8",
    )
    scanner = SecurityScanner(tmp_path)
    report = scanner.scan()
    titles = [f.title for f in report.findings]
    assert any("shell=True" in t for t in titles)
    assert any("eval/exec" in t for t in titles)
    assert any("OpenAI/API" in t for t in titles)

    audit = AuditLogger(data_dir=tmp_path)
    audit.log("test_event", {"cmd": "curl -H 'Authorization: Bearer secret_token_1234567890'"})
    log_text = audit.log_path.read_text(encoding="utf-8")
    assert "secret_token_1234567890" not in log_text
    assert "[REDACTED]" in log_text
