"""Safe workspace path resolution, focused diffs, conflict detection, and undo snapshots."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FileChange:
    """Recorded file mutation for diffing and undo."""

    path: Path
    rel_path: str
    previous_content: str | None  # None if file was newly created
    new_content: str
    diff: str


class WorkspaceBoundaryError(PermissionError):
    """Raised when a path escapes the active workspace root."""


def resolve_workspace_path(root: Path, user_path: str | Path, *, allow_outside: bool = False) -> Path:
    """Resolve `user_path` safely inside `root`, rejecting traversal unless `allow_outside=True`."""
    root_resolved = root.resolve()
    candidate = Path(user_path).expanduser()
    target = candidate.resolve() if candidate.is_absolute() else (root_resolved / candidate).resolve()
    if not allow_outside:
        try:
            target.relative_to(root_resolved)
        except ValueError as exc:
            raise WorkspaceBoundaryError(f"Path '{user_path}' escapes workspace root '{root_resolved}'") from exc
    return target


def _display_rel_path(root: Path, target: Path) -> str:
    try:
        return str(target.relative_to(root.resolve()))
    except ValueError:
        return str(target)


def unified_diff_text(rel_path: str, old_text: str, new_text: str) -> str:
    """Generate a readable unified diff."""
    lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{rel_path}",
        tofile=f"b/{rel_path}",
    )
    return "".join(lines)


@dataclass
class PatchManager:
    """Tracks file changes, detects conflicts, enforces parallel ownership, and supports /undo."""

    root: Path
    history: list[FileChange] = field(default_factory=list)
    active_owners: dict[str, str] = field(default_factory=dict)

    def claim_path(self, rel_or_abs: str | Path, owner: str) -> None:
        target = resolve_workspace_path(self.root, rel_or_abs)
        rel = str(target.relative_to(self.root.resolve()))
        current = self.active_owners.get(rel)
        if current is not None and current != owner:
            raise WorkspaceBoundaryError(f"File '{rel}' is currently owned by parallel agent '{current}'.")
        self.active_owners[rel] = owner

    def release_owner(self, owner: str) -> None:
        for k in [k for k, v in self.active_owners.items() if v == owner]:
            del self.active_owners[k]

    def write_file(
        self,
        rel_or_abs: str | Path,
        content: str,
        owner: str = "system",
        *,
        allow_outside: bool = False,
    ) -> FileChange:
        target = resolve_workspace_path(self.root, rel_or_abs, allow_outside=allow_outside)
        rel = _display_rel_path(self.root, target)
        current = self.active_owners.get(rel)
        if current is not None and current != owner:
            raise WorkspaceBoundaryError(f"Conflict: '{rel}' is owned by '{current}', not '{owner}'.")
        prev = target.read_text(encoding="utf-8") if target.is_file() else None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        diff = unified_diff_text(rel, prev or "", content)
        change = FileChange(path=target, rel_path=rel, previous_content=prev, new_content=content, diff=diff)
        self.history.append(change)
        return change

    def edit_file(
        self,
        rel_or_abs: str | Path,
        target_text: str,
        replacement_text: str,
        owner: str = "system",
        *,
        allow_outside: bool = False,
    ) -> FileChange:
        target = resolve_workspace_path(self.root, rel_or_abs, allow_outside=allow_outside)
        rel = _display_rel_path(self.root, target)
        current_owner = self.active_owners.get(rel)
        if current_owner is not None and current_owner != owner:
            raise WorkspaceBoundaryError(f"Conflict: '{rel}' is owned by '{current_owner}', not '{owner}'.")
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_or_abs}")
        current = target.read_text(encoding="utf-8")
        if target_text not in current:
            raise ValueError(f"Target block not found in {rel_or_abs}; possible edit conflict.")
        updated = current.replace(target_text, replacement_text, 1)
        target.write_text(updated, encoding="utf-8")
        diff = unified_diff_text(rel, current, updated)
        change = FileChange(path=target, rel_path=rel, previous_content=current, new_content=updated, diff=diff)
        self.history.append(change)
        return change

    def undo_last(self) -> FileChange | None:
        """Revert the most recent recorded file mutation."""
        if not self.history:
            return None
        change = self.history.pop()
        if change.previous_content is None:
            if change.path.exists():
                change.path.unlink()
        else:
            change.path.parent.mkdir(parents=True, exist_ok=True)
            change.path.write_text(change.previous_content, encoding="utf-8")
        return change

    def combined_diff(self) -> str:
        return "\n".join(c.diff for c in self.history if c.diff)
