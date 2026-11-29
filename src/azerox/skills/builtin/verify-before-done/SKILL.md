---
name: verify-before-done
description: Run real syntax, lint, test, or DOM checks after every code change before reporting completion.
---

# Verify Before Done

Never report a task as complete without running concrete verification on the actual files you created or modified.

## Checklist
1. **Python**: run `pytest` (or `python -m py_compile <files>`) and `run_linter`.
2. **HTML/CSS/JS**: verify the file exists, parses cleanly (matching tags, valid `<style>`/`<script>`), and contains all requested sections/behaviors.
3. **Web/APIs**: run `browser_action` (`open` / `text`) or `run_command` smoke checks where applicable.
4. **Report observed evidence**: cite exact file paths, commands executed, and actual pass/fail counts—never claim unverified checks.
