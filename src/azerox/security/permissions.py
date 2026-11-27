"""Command risk classification and workspace permission boundaries."""

from __future__ import annotations

import re
from enum import StrEnum


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


_CRITICAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+(/|~|\.\.)"), "Recursive delete targeting root/home/parent"),
    (re.compile(r"\bsudo\b"), "Privilege escalation via sudo"),
    (re.compile(r"\b(mkfs|dd\s+if=|fdisk|parted)\b"), "Disk/filesystem destructive operation"),
    (re.compile(r"\bgit\s+push\b.*(--force|-f)\b"), "Force push to remote repository"),
    (re.compile(r"\bgit\s+reset\s+--hard\b"), "Hard git reset discarding uncommitted work"),
    (re.compile(r"\b(apt|apt-get|dnf|yum|pacman)\s+(install|remove|purge)\b"), "System-wide package modification"),
    (re.compile(r"\bchmod\s+(-R\s+)?777\b"), "Overly permissive file permissions (777)"),
    (re.compile(r"\bcurl\b.*\|\s*(sh|bash)\b"), "Piping remote script directly into shell"),
]

_HIGH_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\b"), "File deletion"),
    (re.compile(r"\bgit\s+(push|clean|checkout\s+--)\b"), "Remote or destructive git operation"),
    (re.compile(r"\bpip3?\s+install\b"), "Python package installation"),
    (re.compile(r"\bnpm\s+install\s+-g\b"), "Global npm package installation"),
    (re.compile(r"\bdocker\s+run\b"), "Container execution"),
]


def classify_command_risk(command: str) -> tuple[RiskLevel, str]:
    """Classify a shell command's risk level and explain why."""
    for pattern, reason in _CRITICAL_PATTERNS:
        if pattern.search(command):
            return RiskLevel.CRITICAL, reason
    for pattern, reason in _HIGH_PATTERNS:
        if pattern.search(command):
            return RiskLevel.HIGH, reason
    if any(op in command for op in (">", ">>", "mv ", "cp ", "mkdir ", "touch ")):
        return RiskLevel.MEDIUM, "Filesystem modification"
    return RiskLevel.LOW, "Read-only or bounded local check"
