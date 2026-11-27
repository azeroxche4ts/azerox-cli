"""Redacted JSONL audit logging for security and tool actions."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from azerox.config.models import default_data_dir
from azerox.config.secrets import redact_secrets


class AuditLogger:
    """Append-only redacted audit log for tool calls, approvals, and security scans."""

    def __init__(self, data_dir: Path | None = None) -> None:
        base = data_dir or default_data_dir()
        self.log_path = base / "audit.jsonl"

    def log(self, event_type: str, details: dict[str, Any], extra_secrets: list[str] | None = None) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        safe_details = json.loads(
            redact_secrets(json.dumps(details, default=str), extra_secrets or ())
        )
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            "details": safe_details,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        try:
            os.chmod(self.log_path, 0o600)
        except OSError:
            pass
