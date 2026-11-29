---
name: cli-tui-builder
description: Design ergonomic CLI and TUI applications using Click, Typer, Rich, prompt_toolkit, or Textual with clear help, progress, and cross-platform support.
---

# CLI & TUI Application Builder

Use this skill when creating or upgrading terminal tools, interactive shells, or TUI dashboards.

## Guidelines
1. **Ergonomic flags & exit codes**: Provide clear `--help`, subcommands, sensible defaults, and non-zero exit codes on errors.
2. **Rich terminal UX**: Use clean tables, panels, spinners/Live views, and non-interactive fallbacks when `!sys.stdin.isatty()`.
3. **Cross-platform safety**: Avoid OS-specific assumptions (`termios`, hard-coded `/bin/sh`, Unix-only `os.chmod`) without graceful Windows/macOS guards.
4. **Verify**: Test via `CliRunner` (both TTY/non-TTY modes) and subprocess `--help` / `--version` smoke checks.
