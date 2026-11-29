"""Antigravity-inspired Red-themed Rich terminal UI, live checklists, and prompt_toolkit styling."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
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
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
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


class PipelineMonitor:
    """Renders a live two-section PIPELINE + AGENT EVENTS panel."""

    def __init__(self, border_style: str = "#b3122d", accent_style: str = "#ff6b81", primary_style: str = "#ff2e4c") -> None:
        self.border_style = border_style
        self.accent_style = accent_style
        self.primary_style = primary_style
        self.stages: list[dict[str, object]] = []
        self.events: list[tuple[str, str, str]] = []

    def set_stage(self, role: str, detail: str, status: str, attempt: int = 1) -> None:
        key = role.strip().upper()
        for st in self.stages:
            if st["role"] == key and st["detail"] == detail:
                st["status"] = status
                st["attempt"] = attempt
                return
        for st in self.stages:
            if st["role"] == key and st["status"] in ("pending", "running"):
                st["detail"] = detail
                st["status"] = status
                st["attempt"] = attempt
                return
        self.stages.append({"role": key, "detail": detail, "status": status, "attempt": attempt})

    def sync_steps(self, steps: list[tuple[str, str, str]]) -> None:
        # Preserve pre-plan stages (ANALYZER/PLANNER) and sync execution steps
        prefix = [s for s in self.stages if s["role"] in ("ANALYZER", "PLANNER")]
        synced: list[dict[str, object]] = list(prefix)
        existing_attempts = {
            (str(s["role"]), str(s["detail"])): int(s.get("attempt", 1))
            for s in self.stages
        }
        for role, title, status in steps:
            rkey = role.strip().upper()
            prev_att = existing_attempts.get((rkey, title), 1)
            synced.append({"role": rkey, "detail": title, "status": status, "attempt": prev_att})
        self.stages = synced

    def add_event(self, role: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        short_msg = " ".join(message.strip().split())
        if len(short_msg) > 72:
            short_msg = short_msg[:69] + "..."
        self.events.append((ts, role.strip().lower(), short_msg))
        if len(self.events) > 8:
            self.events = self.events[-8:]

    def set_event(self, role: str, message: str) -> None:
        """Update the latest event for `role` in place, or append if none exists."""
        ts = datetime.now().strftime("%H:%M:%S")
        rkey = role.strip().lower()
        short_msg = " ".join(message.strip().split())
        if len(short_msg) > 72:
            short_msg = short_msg[:69] + "..."
        for i in range(len(self.events) - 1, -1, -1):
            if self.events[i][1] == rkey:
                self.events[i] = (ts, rkey, short_msg)
                return
        self.events.append((ts, rkey, short_msg))
        if len(self.events) > 8:
            self.events = self.events[-8:]

    def render(self) -> Panel:
        p_lines: list[Text] = [Text("PIPELINE", style=f"bold {self.accent_style}")]
        for st in self.stages:
            status = str(st["status"])
            role = str(st["role"])
            detail = str(st["detail"])
            attempt = int(st.get("attempt", 1))
            if status == "done":
                icon, icon_style, text_style = "✓", "bold #2ecc71", "white"
            elif status == "running":
                icon, icon_style, text_style = "⟳", f"bold {self.primary_style}", "bold white"
            elif status in ("failed", "cancelled"):
                icon, icon_style, text_style = "✗", "bold #ff3b30", "#ff3b30"
            else:
                icon, icon_style, text_style = "◷", "dim #9aa0a6", "dim"

            suffix = f" [attempt {attempt}]" if attempt > 1 else ""
            row = Text(" ")
            row.append(f"{icon} ", style=icon_style)
            row.append(f"{role:<11} ", style=f"bold {text_style}" if status == "running" else text_style)
            row.append(f"{detail}{suffix}", style=text_style)
            p_lines.append(row)

        e_lines: list[Text] = [Text("AGENT EVENTS", style=f"bold {self.accent_style}")]
        for ts, role, msg in self.events:
            row = Text(" ")
            row.append(f"{ts}  ", style="dim #9aa0a6")
            row.append(f"{role:<10} ", style=self.accent_style)
            row.append(msg, style="white")
            e_lines.append(row)

        content = Group(
            *p_lines,
            Rule(style=self.border_style),
            *e_lines,
        )
        return Panel(
            content,
            box=box.ROUNDED,
            border_style=self.border_style,
            padding=(0, 1),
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
        brand.append("▲ Azerox CLI", style=f"bold {p['primary']}")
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
        """Render step status lines: [(role, title, status), ...]."""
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
            self.console.print(f"  {icon} [{style}]{title}[/] [az.accent]({role})[/]")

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
