"""Authorized defensive cybersecurity scanner (static analysis, secret scan, config review)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from azerox.workspace.scanner import WorkspaceScanner


@dataclass
class SecurityFinding:
    """A defensive security finding with severity, evidence, and remediation."""

    severity: str  # CRITICAL | HIGH | MEDIUM | LOW | INFO
    category: str
    file: str
    line: int
    title: str
    evidence: str
    remediation: str


@dataclass
class SecurityReport:
    """Aggregated defensive security assessment for a workspace."""

    workspace: str
    files_scanned: int
    findings: list[SecurityFinding] = field(default_factory=list)

    def counts_by_severity(self) -> dict[str, int]:
        counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "INFO": 0}
        for f in self.findings:
            counts[f.severity] = counts.get(f.severity, 0) + 1
        return counts


_STATIC_RULES: list[tuple[str, str, re.Pattern[str], str, str]] = [
    (
        "HIGH",
        "code-injection",
        re.compile(r"\b(eval|exec)\s*\("),
        "Dynamic code execution via eval/exec",
        "Avoid eval/exec on untrusted input; use ast.literal_eval or explicit parsers.",
    ),
    (
        "HIGH",
        "command-injection",
        re.compile(r"subprocess\.\w+\(.*shell\s*=\s*True"),
        "Subprocess invoked with shell=True",
        "Pass an argument list with shell=False to prevent shell injection.",
    ),
    (
        "HIGH",
        "deserialization",
        re.compile(r"\b(pickle\.loads?|yaml\.load\s*\()"),
        "Unsafe deserialization call",
        "Use json or yaml.safe_load instead of pickle/unsafe yaml.load.",
    ),
    (
        "MEDIUM",
        "weak-crypto",
        re.compile(r"\bhashlib\.(md5|sha1)\s*\("),
        "Weak hash algorithm (MD5/SHA1)",
        "Use SHA-256+ for integrity checks or Argon2/bcrypt for passwords.",
    ),
    (
        "MEDIUM",
        "tls-verification",
        re.compile(r"verify\s*=\s*False"),
        "TLS certificate verification disabled",
        "Enable certificate verification (verify=True) in HTTP clients.",
    ),
]

_SECRET_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("CRITICAL", re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"), "Private key material in repository"),
    ("CRITICAL", re.compile(r"sk-ant-[A-Za-z0-9\-_]{16,}"), "Possible Anthropic API key"),
    ("CRITICAL", re.compile(r"sk-[A-Za-z0-9]{20,}"), "Possible OpenAI/API secret key"),
    ("HIGH", re.compile(r"AKIA[0-9A-Z]{16}"), "Possible AWS Access Key ID"),
    ("HIGH", re.compile(r"(?i)(password|secret|token)\s*=\s*['\"][^'\"]{8,}['\"]"), "Hardcoded credential assignment"),
]


class SecurityScanner:
    """Runs local defensive static analysis and secret scanning on a workspace."""

    def __init__(self, root: Path, excluded_dirs: list[str] | None = None) -> None:
        self.root = root.resolve()
        self.scanner = WorkspaceScanner(self.root, excluded_dirs=excluded_dirs)

    def scan(self, max_files: int = 1000) -> SecurityReport:
        files = self.scanner.list_files(max_files=max_files)
        findings: list[SecurityFinding] = []

        for path in files:
            if path.stat().st_size > 512_000:
                continue
            rel = str(path.relative_to(self.root))
            if path.name == ".env":
                findings.append(
                    SecurityFinding(
                        severity="MEDIUM",
                        category="config",
                        file=rel,
                        line=1,
                        title="Unencrypted .env file present in workspace",
                        evidence=".env file detected",
                        remediation="Ensure .env is listed in .gitignore and never committed.",
                    )
                )
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue

            for idx, line in enumerate(lines, start=1):
                for sev, cat, pat, title, rem in _STATIC_RULES:
                    if pat.search(line):
                        findings.append(
                            SecurityFinding(
                                severity=sev,
                                category=cat,
                                file=rel,
                                line=idx,
                                title=title,
                                evidence=line.strip()[:120],
                                remediation=rem,
                            )
                        )
                for sev, pat, title in _SECRET_RULES:
                    if pat.search(line):
                        findings.append(
                            SecurityFinding(
                                severity=sev,
                                category="secrets",
                                file=rel,
                                line=idx,
                                title=title,
                                evidence="[REDACTED POTENTIAL SECRET]",
                                remediation="Move secrets to environment variables or the encrypted AZEROX vault.",
                            )
                        )

        return SecurityReport(workspace=str(self.root), files_scanned=len(files), findings=findings)
