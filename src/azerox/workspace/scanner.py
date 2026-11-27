"""Project-aware workspace scanner, .gitignore filter, and symbol search."""

from __future__ import annotations

import ast
import fnmatch
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SymbolMatch:
    """A code symbol or text search match within the workspace."""

    path: str
    line: int
    kind: str
    name: str
    preview: str = ""


@dataclass
class ProjectSummary:
    """Structured summary of the current workspace."""

    root: Path
    is_git_repo: bool
    languages: list[str] = field(default_factory=list)
    frameworks: list[str] = field(default_factory=list)
    file_count: int = 0
    top_level_entries: list[str] = field(default_factory=list)
    key_files: list[str] = field(default_factory=list)


_EXT_LANG: dict[str, str] = {
    ".py": "Python",
    ".js": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".jsx": "JavaScript",
    ".go": "Go",
    ".rs": "Rust",
    ".java": "Java",
    ".rb": "Ruby",
    ".php": "PHP",
    ".c": "C",
    ".cpp": "C++",
    ".sh": "Shell",
    ".sql": "SQL",
    ".yaml": "YAML",
    ".yml": "YAML",
}


def find_project_root(start: Path | None = None) -> Path:
    """Locate the nearest project root (.git or pyproject.toml/package.json), or cwd."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists() or (candidate / "pyproject.toml").is_file() or (candidate / "package.json").is_file():
            return candidate
    return current


class WorkspaceScanner:
    """Indexes workspace files respecting .gitignore and exclusion rules."""

    def __init__(self, root: Path, excluded_dirs: list[str] | None = None) -> None:
        self.root = root.resolve()
        self.excluded_dirs = set(
            excluded_dirs
            or [".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"]
        )
        self._gitignore_patterns = self._load_gitignore()

    def _load_gitignore(self) -> list[str]:
        gi = self.root / ".gitignore"
        if not gi.is_file():
            return []
        patterns: list[str] = []
        for line in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("!"):
                continue
            patterns.append(stripped.rstrip("/"))
        return patterns

    def is_excluded(self, rel_path: str) -> bool:
        parts = Path(rel_path).parts
        if any(part in self.excluded_dirs for part in parts):
            return True
        for pat in self._gitignore_patterns:
            if fnmatch.fnmatch(rel_path, pat) or any(fnmatch.fnmatch(p, pat) for p in parts):
                return True
        return False

    def list_files(self, max_files: int = 2000) -> list[Path]:
        """List non-excluded workspace files."""
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            rel_dir = os.path.relpath(dirpath, self.root)
            dirnames[:] = [
                d
                for d in sorted(dirnames)
                if d not in self.excluded_dirs
                and not self.is_excluded(d if rel_dir == "." else f"{rel_dir}/{d}")
            ]
            for fname in sorted(filenames):
                rel = fname if rel_dir == "." else f"{rel_dir}/{fname}"
                if self.is_excluded(rel):
                    continue
                files.append(self.root / rel)
                if len(files) >= max_files:
                    return files
        return files

    def summarize(self) -> ProjectSummary:
        """Analyze languages, frameworks, and key manifests in the workspace."""
        files = self.list_files()
        lang_counts: dict[str, int] = {}
        key_files: list[str] = []
        frameworks: set[str] = set()
        key_names = {
            "pyproject.toml",
            "requirements.txt",
            "setup.py",
            "package.json",
            "Cargo.toml",
            "go.mod",
            "Makefile",
            "Dockerfile",
            "README.md",
        }

        for f in files:
            rel = str(f.relative_to(self.root))
            lang = _EXT_LANG.get(f.suffix.lower())
            if lang:
                lang_counts[lang] = lang_counts.get(lang, 0) + 1
            if f.name in key_names:
                key_files.append(rel)
                text = f.read_text(encoding="utf-8", errors="ignore")[:8192].lower()
                for fw in ("fastapi", "django", "flask", "typer", "click", "pydantic", "pytest", "react", "next", "express"):
                    if fw in text:
                        frameworks.add(fw)

        top_level = sorted(
            p.name for p in self.root.iterdir() if p.name not in self.excluded_dirs
        )[:30]
        ordered_langs = [k for k, _ in sorted(lang_counts.items(), key=lambda x: -x[1])]
        return ProjectSummary(
            root=self.root,
            is_git_repo=(self.root / ".git").exists(),
            languages=ordered_langs,
            frameworks=sorted(frameworks),
            file_count=len(files),
            top_level_entries=top_level,
            key_files=sorted(key_files),
        )

    def search_text(self, query: str, max_results: int = 50) -> list[SymbolMatch]:
        """Search for text/regex across workspace files."""
        matches: list[SymbolMatch] = []
        try:
            pattern = re.compile(query, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(query), re.IGNORECASE)

        for f in self.list_files():
            if f.stat().st_size > 512_000:
                continue
            try:
                content = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(f.relative_to(self.root))
            for idx, line in enumerate(content.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(
                        SymbolMatch(path=rel, line=idx, kind="text", name=query, preview=line.strip()[:160])
                    )
                    if len(matches) >= max_results:
                        return matches
        return matches

    def search_symbols(self, name: str, max_results: int = 30) -> list[SymbolMatch]:
        """Find Python class/function definitions matching `name`."""
        matches: list[SymbolMatch] = []
        needle = name.lower()
        for f in self.list_files():
            if f.suffix != ".py" or f.stat().st_size > 512_000:
                continue
            try:
                src = f.read_text(encoding="utf-8", errors="ignore")
                tree = ast.parse(src)
            except (OSError, SyntaxError):
                continue
            rel = str(f.relative_to(self.root))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if needle in node.name.lower():
                        kind = "class" if isinstance(node, ast.ClassDef) else "function"
                        matches.append(
                            SymbolMatch(
                                path=rel,
                                line=getattr(node, "lineno", 1),
                                kind=kind,
                                name=node.name,
                                preview=f"{kind} {node.name}",
                            )
                        )
                        if len(matches) >= max_results:
                            return matches
        return matches

    def is_git_clean(self) -> bool | None:
        if not (self.root / ".git").exists():
            return None
        res = subprocess.run(
            ["git", "-C", str(self.root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.returncode == 0 and not res.stdout.strip()
