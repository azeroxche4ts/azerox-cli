"""Per-conversation brain/ storage for artifacts, scratch files, uploads, and system logs."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ArtifactMetadata:
    """Metadata attached to a markdown artifact inside brain/<session_id>/."""

    summary: str
    user_facing: bool = True
    request_feedback: bool = False
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        now = _utc_now()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now


class ConversationBrain:
    """Manages <data_dir>/brain/<conversation_id>/ isolation and structured storage."""

    def __init__(
        self,
        data_dir: Path,
        conversation_id: str,
        *,
        parent_brain_dir: Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.conversation_id = conversation_id
        self.root = self.data_dir / "brain" / conversation_id
        self.parent_brain_dir = parent_brain_dir

        self.scratch_dir = self.root / "scratch"
        self.user_uploaded_dir = self.root / ".user_uploaded"
        self.system_dir = self.root / ".system_generated"
        self.logs_dir = self.system_dir / "logs"
        self.steps_dir = self.system_dir / "steps"
        self.tasks_dir = self.system_dir / "tasks"
        self.messages_dir = self.system_dir / "messages"

        self.transcript_path = self.logs_dir / "transcript.jsonl"
        self.transcript_full_path = self.logs_dir / "transcript_full.jsonl"

    def ensure_layout(self) -> Path:
        """Create the brain/<conversation_id>/ directory tree."""
        for d in (
            self.root,
            self.scratch_dir,
            self.user_uploaded_dir,
            self.logs_dir,
            self.steps_dir,
            self.tasks_dir,
            self.messages_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        return self.root

    @staticmethod
    def _safe_name(name: str) -> str:
        cleaned = Path(name).name.strip()
        if not cleaned or cleaned in (".", ".."):
            raise ValueError(f"Invalid filename: {name!r}")
        return cleaned

    def write_artifact(
        self,
        filename: str,
        content: str,
        metadata: ArtifactMetadata | None = None,
    ) -> Path:
        """Write an artifact (.md) and optional metadata sidecar in brain/<conversation_id>/."""
        self.ensure_layout()
        safe = self._safe_name(filename)
        if not safe.endswith(".md"):
            safe = f"{safe}.md"
        target = self.root / safe
        target.write_text(content, encoding="utf-8")
        if metadata is not None:
            meta_path = self.root / f"{safe}.meta.json"
            meta = ArtifactMetadata(
                summary=metadata.summary,
                user_facing=metadata.user_facing,
                request_feedback=metadata.request_feedback,
                created_at=metadata.created_at,
                updated_at=_utc_now(),
            )
            meta_path.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
        return target

    def list_artifacts(self) -> list[tuple[Path, ArtifactMetadata | None]]:
        """List markdown artifacts in brain/<conversation_id>/ with parsed metadata."""
        if not self.root.is_dir():
            return []
        items: list[tuple[Path, ArtifactMetadata | None]] = []
        for md in sorted(self.root.glob("*.md")):
            meta_file = self.root / f"{md.name}.meta.json"
            meta: ArtifactMetadata | None = None
            if meta_file.is_file():
                try:
                    raw = json.loads(meta_file.read_text(encoding="utf-8"))
                    meta = ArtifactMetadata(**raw)
                except Exception:
                    meta = None
            items.append((md, meta))
        return items

    def scratch_path(self, filename: str) -> Path:
        """Return a path inside brain/<conversation_id>/scratch/."""
        self.ensure_layout()
        return self.scratch_dir / self._safe_name(filename)

    def save_user_upload(self, source: Path | str, filename: str | None = None) -> Path:
        """Copy a user-attached file into .user_uploaded/."""
        self.ensure_layout()
        src = Path(source).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Upload source not found: {source}")
        dest = self.user_uploaded_dir / self._safe_name(filename or src.name)
        shutil.copy2(src, dest)
        return dest

    def append_transcript(
        self,
        role: str,
        content: str,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Append a turn to compact transcript.jsonl and full transcript_full.jsonl."""
        self.ensure_layout()
        ts = _utc_now()
        full_entry: dict[str, Any] = {"timestamp": ts, "role": role, "content": content}
        if extra:
            full_entry.update(extra)

        compact_content = content if len(content) <= 500 else content[:497] + "..."
        compact_entry: dict[str, Any] = {"timestamp": ts, "role": role, "content": compact_content}
        if len(content) > 500:
            compact_entry["truncated"] = True

        with self.transcript_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(compact_entry, ensure_ascii=False) + "\n")
        with self.transcript_full_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(full_entry, ensure_ascii=False) + "\n")

    def record_step(
        self,
        step_id: str,
        role: str,
        title: str,
        status: str,
        detail: str = "",
    ) -> Path:
        """Record an execution step under .system_generated/steps/."""
        self.ensure_layout()
        safe_id = self._safe_name(step_id.replace("/", "_"))
        path = self.steps_dir / f"{safe_id}.json"
        payload = {
            "timestamp": _utc_now(),
            "step_id": step_id,
            "role": role,
            "title": title,
            "status": status,
            "detail": detail,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def write_task_log(self, task_id: str, output: str) -> Path:
        """Write background/task output to .system_generated/tasks/task-*.log."""
        self.ensure_layout()
        safe_id = self._safe_name(task_id.replace("/", "_"))
        if not safe_id.startswith("task-"):
            safe_id = f"task-{safe_id}"
        path = self.tasks_dir / f"{safe_id}.log"
        path.write_text(output, encoding="utf-8")
        return path

    def record_message(self, sender: str, recipient: str, content: str) -> Path:
        """Append an inter-agent or system message record to .system_generated/messages/."""
        self.ensure_layout()
        path = self.messages_dir / "messages.jsonl"
        entry = {
            "timestamp": _utc_now(),
            "sender": sender,
            "recipient": recipient,
            "content": content,
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return path

    def for_child_conversation(self, child_id: str) -> ConversationBrain:
        """Create an isolated child brain/ with read-only reference to this parent brain."""
        child = ConversationBrain(
            self.data_dir,
            child_id,
            parent_brain_dir=self.root,
        )
        child.ensure_layout()
        return child
