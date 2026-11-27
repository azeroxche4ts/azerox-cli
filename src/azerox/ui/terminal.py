"""Antigravity-inspired Red-themed Rich terminal UI, live checklists, and prompt_toolkit styling."""

from __future__ import annotations

import getpass
import sys
from collections.abc import Iterable
from pathlib import Path

from prompt_toolkit.application import Application
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import DynamicStyle, Style as PTStyle
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from azerox import __version__
from azerox.config.models import AzeroxConfig, ExecutionMode
from azerox.tools.approvals import ApprovalRequest

UI_THEMES: dict[str, dict[str, str]] = {
    "crimson": {
        "label": "Crimson Red",
        "desc": "Default AZEROX red & charcoal",
        "primary": "#ff2e4c",
        "accent": "#ff6b81",
        "deep": "#b3122d",
        "border": "#b3122d",
        "toolbar_bg": "#1a070b",
        "toolbar_fg": "#f8d7da",
    },
    "cyan": {
        "label": "Cyber Cyan",
        "desc": "Electric cyan & deep teal",
        "primary": "#00e5ff",
        "accent": "#67e8f9",
        "deep": "#0e7490",
        "border": "#0891b2",
        "toolbar_bg": "#061a21",
        "toolbar_fg": "#cffafe",
    },
    "emerald": {
        "label": "Matrix Emerald",
        "desc": "Crisp emerald green & forest",
        "primary": "#22c55e",
        "accent": "#86efac",
        "deep": "#15803d",
        "border": "#16a34a",
        "toolbar_bg": "#061b10",
        "toolbar_fg": "#dcfce7",
    },
    "amber": {
        "label": "Solar Amber",
        "desc": "Warm gold & amber",
        "primary": "#f59e0b",
        "accent": "#fcd34d",
        "deep": "#b45309",
        "border": "#d97706",
        "toolbar_bg": "#1c1304",
        "toolbar_fg": "#fef3c7",
    },
    "violet": {
        "label": "Neon Violet",
        "desc": "Vibrant purple & lavender",
        "primary": "#a855f7",
        "accent": "#d8b4fe",
        "deep": "#7e22ce",
        "border": "#9333ea",
        "toolbar_bg": "#160924",
        "toolbar_fg": "#f3e8ff",
    },
    "ocean": {
        "label": "Cobalt Ocean",
        "desc": "Clean cobalt blue & sky",
        "primary": "#3b82f6",
        "accent": "#93c5fd",
        "deep": "#1d4ed8",
        "border": "#2563eb",
        "toolbar_bg": "#071326",
        "toolbar_fg": "#dbeafe",
    },
}


def build_rich_theme(variant: str) -> Theme:
    p = UI_THEMES.get(variant, UI_THEMES["crimson"])
    return Theme(
        {
            "az.primary": f"bold {p['primary']}",
            "az.accent": p["accent"],
            "az.deep": p["deep"],
            "az.border": p["border"],
            "az.muted": "dim #9aa0a6",
            "az.ok": "bold #2ecc71",
            "az.warn": "bold #f39c12",
            "az.err": "bold #ff3b30",
            "az.badge": f"bold white on {p['deep']}",
        }
    )


def build_prompt_style(variant: str) -> PTStyle:
    p = UI_THEMES.get(variant, UI_THEMES["crimson"])
    return PTStyle.from_dict(
        {
            "prompt": f"bold {p['primary']}",
            "prompt.sep": p["accent"],
            "prompt.line": "#3f4451",
            "bottom-toolbar": "noreverse bg:default #9aa0a6",
            "bottom-toolbar.line": "#3f4451",
            "bottom-toolbar.key": f"bold {p['primary']}",
            "bottom-toolbar.meta": f"{p['accent']}",
            "completion-menu": f"bg:{p['toolbar_bg']} #f8f8f2",
            "completion-menu.completion.current": f"bg:{p['deep']} #ffffff bold",
            "completion-menu.meta.completion": f"bg:{p['toolbar_bg']} #b8bcc4",
            "completion-menu.meta.completion.current": f"bg:{p['deep']} #ffffff",
        }
    )


AZEROX_RED_THEME = build_rich_theme("crimson")
PROMPT_RED_STYLE = build_prompt_style("crimson")


class SlashCommandCompleter(Completer):
    """Interactive slash-command completer with descriptions."""

    def __init__(self, commands: dict[str, str]) -> None:
        self.commands = commands

    def get_completions(self, document: Document, complete_event) -> Iterable[Completion]:
        text = document.text_before_cursor.lstrip()
        if not text.startswith("/"):
            return
        prefix = text.split()[0].lower()
        if " " in text:
            return
        for cmd, desc in self.commands.items():
            if cmd.startswith(prefix):
                yield Completion(
                    cmd,
                    start_position=-len(prefix),
                    display=cmd,
                    display_meta=desc,
                )


class TerminalUI:
    """Themed Rich & prompt_toolkit terminal interface for AZEROX."""

    def __init__(self, console: Console | None = None, theme_variant: str = "crimson") -> None:
        self._custom_console = console is not None
        self.theme_variant = theme_variant if theme_variant in UI_THEMES else "crimson"
        self.palette = UI_THEMES[self.theme_variant]
        self.prompt_style = build_prompt_style(self.theme_variant)
        self.console = console or Console(theme=build_rich_theme(self.theme_variant))

    def set_theme(self, variant: str) -> str:
        key = variant.strip().lower()
        if key not in UI_THEMES:
            raise ValueError(f"Unknown theme '{variant}'. Available: {', '.join(UI_THEMES)}")
        self.theme_variant = key
        self.palette = UI_THEMES[key]
        self.prompt_style = build_prompt_style(key)
        if not self._custom_console:
            self.console = Console(theme=build_rich_theme(key))
        return key

    def print_banner(self, config: AzeroxConfig, workspace: Path) -> None:
        p = self.palette

        brand = Text()
        brand.append("▲ AZEROX", style=f"bold {p['primary']}")
        brand.append(f"  v{__version__}", style=f"{p['accent']}")
        brand.append("  ·  AI Engineering & Assistant Terminal", style="dim white")

        meta = Table.grid(padding=(0, 2))
        meta.add_column(style="dim", no_wrap=True)
        meta.add_column()
        meta.add_row(
            "Provider",
            Text.assemble(
                (f"{config.default_provider}", "bold white"),
                ("  |  ", "dim"),
                ("Model : ", "dim"),
                (f"{config.default_model}", "bold white"),
                ("  |  ", "dim"),
                ("Agents : ", "dim"),
                (f"{len(config.enabled_agents())} active", p["accent"]),
                ("  |  ", "dim"),
                ("Theme : ", "dim"),
                (self.theme_variant, p["accent"]),
            ),
        )
        meta.add_row("Workspace", Text(str(workspace), style="white"))

        body = Table.grid(expand=True)
        body.add_row(brand)
        body.add_row(Text(""))
        body.add_row(meta)

        self.console.print(
            Panel(
                body,
                box=box.ROUNDED,
                border_style=p["border"],
                padding=(1, 2),
            )
        )

    def print_step_checklist(self, steps: list[tuple[str, str, str]]) -> None:
        """Render an Antigravity-style live step checklist: [(role, title, status), ...]."""
        lines: list[str] = []
        for role, title, status in steps:
            if status == "done":
                icon = "[az.ok]✓[/]"
                style = "dim"
            elif status == "running":
                icon = "[az.primary]⟳[/]"
                style = "bold white"
            elif status in ("failed", "cancelled"):
                icon = "[az.err]✗[/]"
                style = "bold #ff3b30"
            else:
                icon = "[az.muted]○[/]"
                style = "az.muted"
            lines.append(f"  {icon} [{style}]{title}[/] [az.accent]({role})[/]")

        self.console.print(
            Panel(
                "\n".join(lines) or "[az.muted]No steps[/]",
                title="[az.primary]Execution Plan[/]",
                border_style=self.palette["border"],
                padding=(0, 1),
            )
        )

    def print_activity(self, role: str, message: str = "") -> None:
        if message:
            self.console.print(f"  [az.accent]▸ {role.lower()}[/]  [az.muted]{message}[/]")
        else:
            self.console.print(f"  [az.accent]▸ {role.lower()}[/]")

    def print_tool_event(self, tool_name: str, summary: str, ok: bool = True) -> None:
        badge = "[az.ok]✓[/]" if ok else "[az.err]✗[/]"
        self.console.print(f"    {badge} [az.accent]{tool_name}[/] [dim]{summary}[/]")

    def print_markdown(self, title: str, body: str) -> None:
        self.console.print(
            Panel(
                Markdown(body),
                title=f"[az.primary]{title}[/]",
                title_align="left",
                box=box.ROUNDED,
                border_style=self.palette["border"],
                padding=(0, 2),
            )
        )

    def print_diff(self, diff_text: str) -> None:
        if not diff_text.strip():
            self.console.print("[az.muted]No diff to display.[/]")
            return
        self.console.print(
            Panel(
                Syntax(diff_text, "diff", theme="monokai", line_numbers=False),
                title="[az.primary]Workspace Diff[/]",
                border_style=self.palette["border"],
            )
        )

    def print_file_links(self, files: list[tuple[str, Path, bool]]) -> None:
        """Render clickable OSC 8 file:// links for created/modified files."""
        if not files:
            return
        parts: list[str] = []
        for rel_path, abs_path, is_new in files:
            uri = abs_path.resolve().as_uri()
            tag = "created" if is_new else "edited"
            parts.append(f"[underline az.accent][link={uri}]{rel_path}[/link][/] [az.muted]({tag})[/]")
        self.console.print("  [az.muted]Files:[/] " + " · ".join(parts) + "  [dim](Ctrl+Click or /open)[/]")

    def print_file_preview(self, path: Path, rel_path: str, content: str) -> None:
        """Display a syntax-highlighted file preview with a clickable file:// title link."""
        uri = path.resolve().as_uri()
        lexer = Syntax.guess_lexer(str(path), code=content)
        self.console.print(
            Panel(
                Syntax(content, lexer, theme="monokai", line_numbers=True, word_wrap=False),
                title=f"[az.primary][link={uri}]{rel_path}[/link][/]",
                subtitle=f"[az.muted]{uri}[/]",
                title_align="left",
                box=box.ROUNDED,
                border_style=self.palette["border"],
                padding=(0, 1),
            )
        )

    def print_error(self, message: str) -> None:
        self.console.print(f"[az.err]✗ Error:[/] {message}")

    def print_info(self, message: str) -> None:
        self.console.print(f"[az.accent]▸[/] {message}")

    def print_table(self, title: str, columns: list[str], rows: list[list[str]]) -> None:
        table = Table(
            title=f"[az.primary]{title}[/]",
            box=box.ROUNDED,
            border_style=self.palette["border"],
            header_style=f"bold {self.palette['accent']}",
            show_lines=False,
        )
        for col in columns:
            table.add_column(col)
        for row in rows:
            table.add_row(*row)
        self.console.print(table)

    def prompt_approval(self, req: ApprovalRequest) -> bool:
        accent = self.palette["accent"]
        primary = self.palette["primary"]
        self.console.print(
            Panel(
                f"[bold {accent}]Action:[/] {req.action}\n"
                f"[bold {accent}]Target:[/] {req.target}\n"
                f"[bold {accent}]Risk:[/] [az.warn]{req.risk.value.upper()}[/]\n"
                f"[bold {accent}]Details:[/] {req.details}",
                title="[az.badge] APPROVAL REQUIRED [/]",
                border_style=primary,
            )
        )
        try:
            ans = self.console.input(f"[bold {primary}]Approve this action? [y/N]: [/]").strip().lower()
            return ans in ("y", "yes")
        except (EOFError, KeyboardInterrupt):
            return False

    @staticmethod
    def prompt_secret(prompt_text: str) -> str:
        return getpass.getpass(prompt_text)

    @property
    def is_interactive(self) -> bool:
        return sys.stdin.isatty() and sys.stdout.isatty()

    async def select_option(
        self,
        title: str,
        options: list[tuple[str, str, str]],
        current: str | None = None,
    ) -> str | None:
        """Interactive Antigravity-style arrow-key list selector.

        Args:
            title: Header shown above the list.
            options: List of (value, label, description) tuples.
            current: Optional currently active value to mark and pre-focus.

        Returns:
            Selected value, or None if cancelled or non-interactive.
        """
        if not options or not self.is_interactive:
            return None

        idx = 0
        if current is not None:
            for i, (val, _, _) in enumerate(options):
                if val == current:
                    idx = i
                    break

        state = {"index": idx, "result": None}
        kb = KeyBindings()

        @kb.add("up")
        @kb.add("k")
        def _up(event) -> None:
            state["index"] = (state["index"] - 1) % len(options)

        @kb.add("down")
        @kb.add("j")
        def _down(event) -> None:
            state["index"] = (state["index"] + 1) % len(options)

        @kb.add("enter")
        def _select(event) -> None:
            state["result"] = options[state["index"]][0]
            event.app.exit(result=state["result"])

        @kb.add("escape")
        @kb.add("q")
        @kb.add("c-c")
        def _cancel(event) -> None:
            state["result"] = None
            event.app.exit(result=None)

        def _render():
            fragments: list[tuple[str, str]] = [
                ("class:sel.title", f" {title}\n"),
            ]
            max_label = max((len(lbl) for _, lbl, _ in options), default=10)
            for i, (val, label, desc) in enumerate(options):
                is_cur = i == state["index"]
                is_active = current is not None and val == current
                pointer = "❯" if is_cur else " "
                active_dot = "●" if is_active else " "
                padded_label = label.ljust(max_label + 2)
                if is_cur:
                    fragments.append(("class:sel.current", f" {pointer} {active_dot} {padded_label}"))
                    if desc:
                        fragments.append(("class:sel.current.desc", f" {desc} "))
                    fragments.append(("", "\n"))
                else:
                    fragments.append(("class:sel.item", f" {pointer} {active_dot} {padded_label}"))
                    if desc:
                        fragments.append(("class:sel.desc", f" {desc}"))
                    fragments.append(("", "\n"))
            fragments.append(("class:sel.hint", " ↑/↓ Navigate • Enter Select • Esc Cancel"))
            return fragments

        p = self.palette
        selector_style = PTStyle.from_dict(
            {
                "sel.title": f"bold {p['primary']}",
                "sel.current": f"bg:{p['deep']} #ffffff bold",
                "sel.current.desc": f"bg:{p['deep']} {p['toolbar_fg']}",
                "sel.item": "#f3f4f6",
                "sel.desc": "#9aa0a6",
                "sel.hint": f"dim {p['accent']}",
            }
        )

        app: Application[str | None] = Application(
            layout=Layout(Window(content=FormattedTextControl(_render), always_hide_cursor=True)),
            key_bindings=kb,
            style=selector_style,
            full_screen=False,
            erase_when_done=True,
        )
        return await app.run_async()

    def clear(self) -> None:
        if self.console.quiet:
            self.console.clear()
            return
        try:
            sys.stdout.flush()
        except Exception:
            pass
        target = sys.__stdout__ if (sys.__stdout__ is not None and sys.__stdout__.isatty()) else sys.stdout
        if target.isatty():
            # Home cursor, clear visible screen (2J), then erase scrollback (3J).
            # 3J must come after 2J so terminals like VTE/GNOME Terminal don't
            # scroll the old screen into scrollback after 3J has already run.
            target.write("\x1b[H\x1b[2J\x1b[3J")
            target.flush()
        else:
            self.console.clear()
