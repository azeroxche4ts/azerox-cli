---
name: code-engineer
description: Write, refactor, and debug code across Python, JS/TS, Rust, Go, C/C++, Java, Bash, and SQL with targeted diffs and tests.
---

# Multi-Language Code Engineering & Debugging

Use this skill for writing, modifying, refactoring, and debugging software in any programming language.

## Workflow
1. **Understand before editing**: Use `search_code` and targeted `read_file` ranges to see existing conventions, types, and helpers.
2. **Reproduce first when debugging**: Run failing tests/commands via `run_command` to observe exact tracebacks or compiler errors before patching.
3. **Clean modular edits**: Reuse existing patterns, avoid duplicating logic, keep diffs minimal with `edit_file` (or `write_file` for new files), and preserve unrelated comments.
4. **Verify**: Run language-appropriate checks (`pytest`, `npm test`, `cargo test`, `go test`, `tsc --noEmit`, `ruff`) after edits until everything passes.
