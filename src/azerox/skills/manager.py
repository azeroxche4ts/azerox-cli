"""Installed skills manager for discovering, toggling, installing, and matching SKILL.md modules."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from azerox.config.models import AzeroxConfig, default_config_dir
from azerox.config.settings import save_config


@dataclass(frozen=True)
class SkillInfo:
    """Metadata and location of an installed SKILL.md skill."""

    name: str
    description: str
    source: str
    path: Path
    enabled: bool = True

    def read_instructions(self, max_chars: int = 4000) -> str:
        text = self.path.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            return text[:max_chars] + "\n... [truncated]"
        return text


def _parse_frontmatter(skill_md: Path) -> tuple[str, str]:
    """Extract (name, description) from YAML frontmatter if present."""
    raw = skill_md.read_text(encoding="utf-8", errors="replace")
    name = skill_md.parent.name
    desc = ""
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) >= 3:
            try:
                meta = yaml.safe_load(parts[1]) or {}
                if isinstance(meta, dict):
                    name = str(meta.get("name") or name).strip()
                    desc = str(meta.get("description") or "").strip()
            except Exception:
                pass
    if not desc:
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith(("#", "---")):
                desc = stripped[:160]
                break
    return name, desc


BUILTIN_SKILLS_DIR = Path(__file__).resolve().parent / "builtin"


class SkillManager:
    """Manages skills installed inside AZEROX (~/.config/azerox/skills and workspace .azerox/skills)."""

    def __init__(
        self,
        config: AzeroxConfig,
        *,
        workspace: Path | None = None,
        config_dir: Path | None = None,
        extra_roots: list[tuple[str, Path]] | None = None,
    ) -> None:
        self.config = config
        self.workspace = workspace
        self.config_dir = config_dir or default_config_dir()
        self.user_skills_dir = self.config_dir / "skills"
        self._extra_roots = extra_roots

    def skill_roots(self) -> list[tuple[str, Path]]:
        if self._extra_roots is not None:
            return list(self._extra_roots)
        roots: list[tuple[str, Path]] = [
            ("azerox", self.user_skills_dir),
        ]
        if self.workspace is not None:
            roots.append(("workspace", self.workspace / ".azerox" / "skills"))
            for rel in ("skills", ".skills", ".claude/skills", ".agents/skills", ".gemini/skills", ".cursor/skills"):
                cand = self.workspace / rel
                if cand.is_dir():
                    roots.append(("workspace", cand))
        if BUILTIN_SKILLS_DIR.is_dir():
            roots.append(("builtin", BUILTIN_SKILLS_DIR))
        return roots

    def list_skills(self) -> list[SkillInfo]:
        disabled = {s.lower() for s in self.config.disabled_skills}
        seen: dict[str, SkillInfo] = {}
        for source, root in self.skill_roots():
            if not root.is_dir():
                continue
            for entry in sorted(root.iterdir()):
                if not entry.is_dir():
                    continue
                skill_md = entry / "SKILL.md"
                if not skill_md.is_file():
                    continue
                name, desc = _parse_frontmatter(skill_md)
                key = name.lower()
                if key in seen:
                    continue
                seen[key] = SkillInfo(
                    name=name,
                    description=desc,
                    source=source,
                    path=skill_md,
                    enabled=key not in disabled,
                )
        return sorted(seen.values(), key=lambda s: s.name.lower())

    def get_skill(self, name: str) -> SkillInfo | None:
        target = name.strip().lower()
        for skill in self.list_skills():
            if skill.name.lower() == target or skill.path.parent.name.lower() == target:
                return skill
        return None

    def search(self, query: str) -> list[SkillInfo]:
        q = query.strip().lower()
        if not q:
            return self.list_skills()
        return [
            s
            for s in self.list_skills()
            if q in s.name.lower() or q in s.description.lower() or q in s.source.lower()
        ]

    def set_enabled(self, name: str, enabled: bool) -> SkillInfo | None:
        skill = self.get_skill(name)
        if skill is None:
            return None
        key = skill.name.lower()
        disabled = [s for s in self.config.disabled_skills if s.lower() != key]
        if not enabled:
            disabled.append(skill.name)
        self.config.disabled_skills = disabled
        save_config(self.config, config_dir=self.config_dir)
        return SkillInfo(
            name=skill.name,
            description=skill.description,
            source=skill.source,
            path=skill.path,
            enabled=enabled,
        )

    def install_from_path(self, source_path: Path) -> SkillInfo:
        """Install a skill directory (or SKILL.md file) into ~/.config/azerox/skills/."""
        src = source_path.expanduser().resolve()
        if src.is_file() and src.name == "SKILL.md":
            src = src.parent
        skill_md = src / "SKILL.md"
        if not src.is_dir() or not skill_md.is_file():
            raise FileNotFoundError(f"No SKILL.md found in {source_path}")

        name, desc = _parse_frontmatter(skill_md)
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-").lower() or src.name
        dest_dir = self.user_skills_dir / slug
        self.user_skills_dir.mkdir(parents=True, exist_ok=True)
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.copytree(src, dest_dir)
        installed_md = dest_dir / "SKILL.md"
        return SkillInfo(
            name=name,
            description=desc,
            source="azerox",
            path=installed_md,
            enabled=name.lower() not in {s.lower() for s in self.config.disabled_skills},
        )

    def install_from_git(self, repo_url: str) -> list[SkillInfo]:
        """Clone a Git repository and install any SKILL.md skill(s) inside it."""
        url = repo_url.strip()
        if not url.startswith(("https://", "http://", "git@")):
            raise ValueError(f"Invalid Git URL: {repo_url}")
        with tempfile.TemporaryDirectory(prefix="azerox_skill_") as tmpdir:
            dest = Path(tmpdir) / "repo"
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", url, str(dest)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"git clone failed: {proc.stderr.strip() or proc.stdout.strip()}")
            candidates: list[Path] = []
            if (dest / "SKILL.md").is_file():
                candidates.append(dest)
            skills_sub = dest / "skills"
            if skills_sub.is_dir():
                for child in sorted(skills_sub.iterdir()):
                    if child.is_dir() and (child / "SKILL.md").is_file():
                        candidates.append(child)
            if not candidates:
                for md in sorted(dest.rglob("SKILL.md")):
                    candidates.append(md.parent)
            if not candidates:
                raise FileNotFoundError(f"No SKILL.md found in repository {repo_url}")
            installed: list[SkillInfo] = []
            for cand in candidates:
                installed.append(self.install_from_path(cand))
            return installed

    def remove(self, name: str) -> bool:
        """Remove a user-installed skill from ~/.config/azerox/skills/."""
        skill = self.get_skill(name)
        if skill is None or skill.source != "azerox":
            return False
        shutil.rmtree(skill.path.parent)
        self.config.disabled_skills = [
            s for s in self.config.disabled_skills if s.lower() != skill.name.lower()
        ]
        save_config(self.config, config_dir=self.config_dir)
        return True

    def match_for_goal(self, goal: str, limit: int = 2) -> list[SkillInfo]:
        """Return enabled skills relevant to the user's goal."""
        goal_lower = goal.lower()
        tokens = {t for t in re.findall(r"[a-z0-9_-]{3,}", goal_lower)}
        if not tokens:
            return []
        scored: list[tuple[int, SkillInfo]] = []
        for skill in self.list_skills():
            if not skill.enabled:
                continue
            name_lower = skill.name.lower()
            desc_lower = skill.description.lower()
            body_lower = ""
            try:
                body_lower = skill.path.read_text(encoding="utf-8", errors="replace").lower()
            except OSError:
                pass
            score = 0
            if name_lower in goal_lower:
                score += 5
            for tok in tokens:
                if tok in name_lower:
                    score += 3
                elif tok in desc_lower:
                    score += 2
                elif tok in body_lower:
                    score += 1
            if score >= 3:
                scored.append((score, skill))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [s for _, s in scored[:limit]]

    def catalog_summary(self, max_items: int = 100, *, compact: bool = False) -> str:
        """Return a summary of enabled installed skills and their SKILL.md paths."""
        enabled = [s for s in self.list_skills() if s.enabled]
        if not enabled:
            return ""
        if compact:
            custom_first = [s for s in enabled if s.source != "builtin"]
            builtins = [s for s in enabled if s.source == "builtin"]
            lines = ["[Installed Skills (accessible via read_file)]"]
            for s in custom_first[:15]:
                lines.append(f"- {s.name} ({s.source}): {s.path}")
            if builtins:
                lines.append("Built-in skills: " + ", ".join(s.name for s in builtins))
            return "\n".join(lines)
        lines = ["[Installed Skills (automatically accessible via read_file)]"]
        for s in enabled[:max_items]:
            desc = " ".join(s.description.split())
            if len(desc) > 100:
                desc = desc[:97] + "..."
            lines.append(f"- {s.name} ({s.source}): {desc or 'No description'} [path: {s.path}]")
        if len(enabled) > max_items:
            lines.append(f"... and {len(enabled) - max_items} more installed skill(s)")
        return "\n".join(lines)
