"""Tests for the AZEROX installed skills manager and /skills slash command."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rich.console import Console

from azerox.app import AzeroxApp
from azerox.config.models import AzeroxConfig
from azerox.skills.manager import SkillManager
from azerox.ui.terminal import TerminalUI


def _create_skill(root: Path, folder_name: str, name: str, description: str, body: str = "## Steps\n1. Do work.") -> Path:
    sdir = root / folder_name
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return sdir


def test_skill_manager_discover_toggle_install_remove_and_match(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfg"
    user_skills = cfg_dir / "skills"
    ws_skills = tmp_path / "ws" / ".azerox" / "skills"
    ext_skill_src = tmp_path / "external_skill"

    _create_skill(ws_skills, "fastapi-audit", "fastapi-audit", "Audit FastAPI routes and Pydantic schemas")
    ext_skill_dir = _create_skill(ext_skill_src, "custom-k8s", "custom-k8s", "Kubernetes manifest hardening helper")

    cfg = AzeroxConfig()
    mgr = SkillManager(
        cfg,
        workspace=tmp_path / "ws",
        config_dir=cfg_dir,
        extra_roots=[("azerox", user_skills), ("workspace", ws_skills)],
    )

    # Install external skill into ~/.config/azerox/skills
    installed = mgr.install_from_path(ext_skill_dir)
    assert installed.name == "custom-k8s"
    assert installed.source == "azerox"

    skills = mgr.list_skills()
    assert {s.name for s in skills} == {"custom-k8s", "fastapi-audit"}
    assert len(mgr.search("fastapi")) == 1

    # Match for goal
    matched = mgr.match_for_goal("please audit our fastapi routes")
    assert len(matched) == 1 and matched[0].name == "fastapi-audit"

    # Disable and verify it no longer matches
    disabled = mgr.set_enabled("fastapi-audit", False)
    assert disabled is not None and disabled.enabled is False
    assert mgr.match_for_goal("please audit our fastapi routes") == []

    # Re-enable
    enabled = mgr.set_enabled("fastapi-audit", True)
    assert enabled is not None and enabled.enabled is True

    # Remove user-installed skill
    assert mgr.remove("custom-k8s") is True
    assert mgr.get_skill("custom-k8s") is None
    # Workspace skill cannot be removed via remove()
    assert mgr.remove("fastapi-audit") is False


def test_skills_slash_command(tmp_path: Path) -> None:
    ws_skills = tmp_path / ".azerox" / "skills"
    _create_skill(ws_skills, "my-skill", "my-skill", "Test skill description")

    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        assert await app.handle_input("/skills list") is True
        assert await app.handle_input("/skills search my-skill") is True
        assert await app.handle_input("/skills view my-skill") is True
        assert await app.handle_input("/skills disable my-skill") is True
        assert "my-skill" in app.config.disabled_skills
        assert await app.handle_input("/skills enable my-skill") is True
        assert "my-skill" not in app.config.disabled_skills

    asyncio.run(_run())


def test_skill_roots_only_include_azerox_and_workspace(tmp_path: Path) -> None:
    mgr = SkillManager(AzeroxConfig(), workspace=tmp_path, config_dir=tmp_path / "cfg")
    sources = [src for src, _ in mgr.skill_roots()]
    assert sources == ["azerox", "workspace", "builtin"]
    builtin_names = {s.name for s in mgr.list_skills() if s.source == "builtin"}
    assert {
        "spec-first",
        "frontend-craft",
        "verify-before-done",
        "project-scaffolder",
        "api-backend-builder",
        "docx",
        "pptx",
        "xlsx",
        "pdf",
        "docs-export",
        "frontend-design",
        "skill-creator",
        "file-analyzer",
        "web-research",
        "code-engineer",
        "data-viz",
        "content-writer",
        "llm-customization",
        "git-workflow",
        "docker-kubernetes",
        "sql-migrations",
        "cicd-github-actions",
        "perf-profiling",
        "react-nextjs",
        "fastapi-services",
        "cli-tui-builder",
        "incident-postmortem",
        "mcp-server-builder",
        "linux-kali-tooling",
        "release-packaging",
    }.issubset(builtin_names)
    assert len(builtin_names) >= 63
    assert any(s.name == "docker-kubernetes" for s in mgr.match_for_goal("build multi-stage dockerfile and kubernetes probes"))
    assert any(s.name == "mcp-server-builder" for s in mgr.match_for_goal("create json-rpc mcp server for azerox"))
    assert any(s.name == "pdf" for s in mgr.match_for_goal("merge pdf and ocr scanned file"))
    assert any(s.name == "xlsx" for s in mgr.match_for_goal("create xlsx spreadsheet with formulas"))
    assert any(s.name == "llm-customization" for s in mgr.match_for_goal("prepare jsonl data for qlora fine-tuning and rag"))
    assert len(builtin_names) >= 50
    assert any(s.name == "android-mobile-dev" for s in mgr.match_for_goal("build jetpack compose app with shizuku and adb"))
    assert any(s.name == "cyber-threat-intelligence" for s in mgr.match_for_goal("write yara and sigma rules for mitre att&ck"))
    assert any(s.name == "robotics-physical-automation" for s in mgr.match_for_goal("ros 2 slam obstacle detection and path planning"))


def test_skills_install_local_via_slash_command(tmp_path: Path) -> None:
    src_skill = _create_skill(tmp_path / "src_repo" / "skills", "unslop", "unslop", "Remove AI slop from UI")

    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        assert await app.handle_input(f"/skills install {src_skill}") is True
        assert app.skills.get_skill("unslop") is not None

    asyncio.run(_run())


def test_skill_manager_auto_discovers_workspace_skill_dirs_and_catalog(tmp_path: Path) -> None:
    _create_skill(tmp_path / ".claude" / "skills", "claude-helper", "claude-helper", "Claude workspace skill")
    _create_skill(tmp_path / "skills", "local-dev", "local-dev", "Local workspace dev skill")

    cfg = AzeroxConfig()
    mgr = SkillManager(cfg, workspace=tmp_path, config_dir=tmp_path / "cfg")
    names = {s.name for s in mgr.list_skills()}
    assert {"claude-helper", "local-dev"}.issubset(names)

    summary = mgr.catalog_summary()
    assert "claude-helper" in summary
    assert "local-dev" in summary
    assert "SKILL.md" in summary

    mgr.set_enabled("claude-helper", False)
    summary_after = mgr.catalog_summary()
    assert "claude-helper" not in summary_after
    assert "local-dev" in summary_after
