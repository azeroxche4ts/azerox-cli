---
name: project-scaffolder
description: Bootstrap clean, modular new projects with proper directory structure, dependency manifests, and setup docs.
---

# Project Scaffolder

Use this skill when starting a new application, CLI, library, or service from scratch.

## Guidelines
1. **Dedicated directory**: avoid dumping unrelated project files directly into the user's home directory; organize into a clean folder structure (`src/`, `tests/`, `README.md`).
2. **Minimal dependencies**: declare only required packages in `pyproject.toml`, `package.json`, or `requirements.txt`.
3. **Runnable entrypoint**: include a clear entrypoint (`main.py`, `index.html`, or CLI script) and verify it runs cleanly.
