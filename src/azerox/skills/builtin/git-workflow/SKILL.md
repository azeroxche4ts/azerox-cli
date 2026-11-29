---
name: git-workflow
description: Execute clean Git workflows—branching, conventional commits, conflict resolution, bisecting regressions, PR summaries, and safe history cleanup.
---

# Git Workflow & History Hygiene

Use this skill for branch management, conflict resolution, regression hunting, and pull request preparation.

## Guidelines
1. **Inspect before changing**: Run `git status`, `git diff`, and `git log -n 10 --oneline` before staging or resetting anything.
2. **Scoped commits**: Stage only relevant files; never commit secrets (`.env`, `vault.enc`, tokens, keys) or unrelated artifacts.
3. **Regression hunting**: Use `git bisect` with an automated test command to pinpoint exact breaking commits.
4. **Safety**: Avoid force-pushing or rewriting shared history (`rebase`, `reset --hard`) unless explicitly requested.
