---
name: release-packaging
description: Package Python/Node projects cleanly with pyproject.toml, package.json, package-data, semantic versioning, changelogs, and install verification.
---

# Release & Packaging Engineering

Use this skill when preparing releases, fixing packaging metadata, or building distributable wheels/packages.

## Guidelines
1. **Manifest completeness**: Verify `pyproject.toml` / `package.json` declares all runtime dependencies, entrypoints, `python_requires`, and non-code `package-data` (`SKILL.md`, templates, assets).
2. **Clean build check**: Build inside an isolated/clean check (`python -m pip check` or `python -m build --no-isolation` / dry-run) and verify installed scripts run cleanly.
3. **Versioning & notes**: Align version bumps across `__init__.py`, `pyproject.toml`, and release notes/CHANGELOG.
