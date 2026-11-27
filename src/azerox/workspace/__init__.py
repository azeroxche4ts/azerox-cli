"""Workspace scanning, context building, and patch management."""

from azerox.workspace.patches import FileChange, PatchManager, WorkspaceBoundaryError, resolve_workspace_path
from azerox.workspace.scanner import ProjectSummary, SymbolMatch, WorkspaceScanner, find_project_root

__all__ = [
    "FileChange",
    "PatchManager",
    "ProjectSummary",
    "SymbolMatch",
    "WorkspaceBoundaryError",
    "WorkspaceScanner",
    "find_project_root",
    "resolve_workspace_path",
]
