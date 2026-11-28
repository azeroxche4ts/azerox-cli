"""Core AZEROX application controller, slash command engine, and interactive REPL."""

from __future__ import annotations

import asyncio
import shutil
import signal
import sys
import termios
import time
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.styles import DynamicStyle

from azerox import __version__
from azerox.agents.catalog import AGENT_CATALOG, CatalogAgent, resolve_agent_profile, search_agent_catalog
from azerox.agents.orchestrator import MultiAgentOrchestrator
from azerox.agents.roles import ROLE_AGENT_CLASSES
from azerox.config.models import (
    DEFAULT_AGENT_DESCRIPTIONS,
    AgentConfig,
    AgentRole,
    AzeroxConfig,
    ExecutionMode,
    MCPServerConfig,
    ProviderConfig,
    default_data_dir,
)
from azerox.config.secrets import CUSTOM_PROVIDER_PRESETS, PROVIDER_ENV_VARS, SecretVault
from azerox.config.settings import PROJECT_CONFIG_NAME, load_config, save_config
from azerox.providers.base import ProviderCategory
from azerox.providers.registry import build_registry
from azerox.routing.policies import RoutingRequest
from azerox.routing.router import ModelRouter
from azerox.skills.manager import SkillManager
from azerox.security.audit import AuditLogger
from azerox.security.scanner_sec import SecurityScanner
from azerox.tasks.persistence import StateStore
from azerox.tools.approvals import ApprovalManager
from azerox.tools.shell import run_command_async
from azerox.tools.toolbox import Toolbox
from azerox.ui.key_gui import launch_key_setup_gui
from azerox.ui.terminal import PROMPT_RED_STYLE, UI_THEMES, PipelineMonitor, SlashCommandCompleter, TerminalUI
from azerox.ui.usage_gui import launch_usage_tokens_gui
from azerox.workspace.patches import PatchManager, resolve_workspace_path
from azerox.workspace.scanner import WorkspaceScanner, find_project_root

SLASH_COMMANDS: dict[str, str] = {
    "/help": "Show available slash commands and usage",
    "/init": "Initialize .azerox.yaml in the workspace and scan the project",
    "/status": "Show active provider, model, mode, agents, and workspace status",
    "/models": "Show models for active provider or switch model (/models [<provider>|all])",
    "/all-models": "List and select from all available models across all providers",
    "/provider": "List providers or switch active provider (/provider <name>)",
    "/keys": "Manage API keys (/keys gui|add|list|test|remove)",
    "/setup": "Open graphical API key & provider setup window",
    "/agents": "List, enable/disable, or assign models to agents",
    "/skills": "Manage installed skills (/skills list|search|view|enable|disable|install|remove)",
    "/mcp": "Manage MCP servers (/mcp list|add|enable|disable|remove)",
    "/tasks": "List persisted tasks and statuses",
    "/plan": "Switch to PLAN mode or plan a task without modifying files",
    "/mode": "Switch execution mode (/mode plan|assisted|autonomous)",
    "/approve": "Approve pending requests or switch to ASSISTED mode",
    "/reject": "Clear pending approval requests",
    "/diff": "Show recorded file diffs and git diff",
    "/grep": "Search workspace code or Python symbols (/grep <query>)",
    "/read": "View a workspace file with line numbers (/read <path> [start] [end])",
    "/git": "Git workspace dashboard (/git [status|log|diff|branch])",
    "/lint": "Run project linter / syntax checks",
    "/test": "Run project test suite",
    "/debug": "Run Debugger agent on an error, traceback, or failing command",
    "/docs": "Run Documentation agent to generate or update project docs",
    "/review": "Run Code Reviewer agent on current workspace/diff",
    "/security": "Run authorized defensive security scan on workspace",
    "/export": "Export session summary & tasks to Markdown (/export <file.md>)",
    "/cost": "Show token usage and estimated USD cost",
    "/usage": "AI Usage & Cost Dashboard (/usage [today|week|month|all|providers|models|agents|costs|limits|history|export|reset])",
    "/tokens": "Token & Context Inspector (/tokens [current|prompt|response|context|history|model|agents|estimate|compare|breakdown|budget])",
    "/history": "Show recent AZEROX sessions",
    "/resume": "Resume a previous session (/resume <session_id>)",
    "/undo": "Revert the most recent recorded file edit",
    "/open": "Open or preview a file inside the terminal (/open [path] | --edit [path])",
    "/config": "Inspect or update config (/config mode <plan|assisted|autonomous> | save)",
    "/theme": "Select or switch the active UI color theme",
    "/doctor": "Run environment, provider, and vault diagnostics",
    "/clear": "Stop all tasks, clear conversation, and start a new one",
    "/exit": "Exit AZEROX",
}


class AzeroxApp:
    """Coordinates config, vault, providers, orchestrator, persistence, and UI."""

    def __init__(
        self,
        workspace: Path | None = None,
        config_dir: Path | None = None,
        data_dir: Path | None = None,
        ui: TerminalUI | None = None,
        provider_override: str | None = None,
        model_override: str | None = None,
        agents_limit: int | None = None,
        mode_override: ExecutionMode | None = None,
        transport=None,
    ) -> None:
        self.workspace = find_project_root(workspace)
        self.config_dir = config_dir
        self.data_dir = data_dir or default_data_dir()
        self.ui = ui or TerminalUI()
        self.config: AzeroxConfig = load_config(self.workspace, config_dir=self.config_dir)
        if self.config.theme in UI_THEMES:
            self.ui.set_theme(self.config.theme)

        if provider_override:
            self.config.default_provider = provider_override.lower()
            if not model_override:
                pcfg = self.config.providers.get(self.config.default_provider)
                if pcfg and pcfg.default_model:
                    self.config.default_model = pcfg.default_model
        if model_override:
            self.config.default_model = model_override
        if agents_limit is not None:
            self.config.max_parallel_agents = max(1, min(agents_limit, 16))
        if mode_override is not None:
            self.config.execution_mode = mode_override

        self.vault = SecretVault(config_dir=self.config_dir)
        self.transport = transport
        self.registry = build_registry(self.config, self.vault, transport=self.transport)
        self.router = ModelRouter(self.config, self.registry)
        self.scanner = WorkspaceScanner(self.workspace, excluded_dirs=self.config.excluded_dirs)
        self.patches = PatchManager(self.workspace)
        self.audit = AuditLogger(data_dir=self.data_dir)
        self.approvals = ApprovalManager(
            mode=self.config.execution_mode,
            require_approval_for_mutations=self.config.require_approval_for_mutations,
            callback=self.ui.prompt_approval,
        )
        self.toolbox = Toolbox(
            workspace=self.workspace,
            approvals=self.approvals,
            patches=self.patches,
            scanner=self.scanner,
            audit=self.audit,
            command_timeout=self.config.command_timeout_seconds,
            max_output_bytes=self.config.max_output_bytes,
        )
        self.store = StateStore(db_path=self.data_dir / "azerox.db")
        self.skills = SkillManager(
            self.config,
            workspace=self.workspace,
            config_dir=self.config_dir,
        )
        self.session_id: str = "default"
        self._task_queue: asyncio.Queue[str] | None = None
        self._current_run_task: asyncio.Task[None] | None = None
        self._active_tasks: set[asyncio.Task[object]] = set()
        self._clearing: bool = False
        self.orchestrator = MultiAgentOrchestrator(
            config=self.config,
            router=self.router,
            toolbox=self.toolbox,
            scanner=self.scanner,
            store=self.store,
            skills=self.skills,
        )

    async def initialize(self) -> None:
        await self.store.initialize()
        self.session_id = await self.store.create_session(
            str(self.workspace),
            self.config.execution_mode.value,
            self.config.default_provider,
            self.config.default_model,
        )

    def _refresh_gateway(self) -> None:
        self.registry = build_registry(self.config, self.vault, transport=self.transport)
        self.router = ModelRouter(self.config, self.registry)
        self.orchestrator.router = self.router
        self.approvals.mode = self.config.execution_mode

    def _redraw_top_banner(self) -> None:
        if self.ui.is_interactive:
            self.ui.clear()
            self.ui.print_banner(self.config, self.workspace)

    async def handle_input(self, raw_input: str) -> bool:
        """Process a slash command or natural-language prompt. Returns False to exit."""
        text = raw_input.strip()
        if not text:
            return True
        if text == "?":
            self.ui.print_table(
                "Keyboard & Command Shortcuts",
                ["Shortcut / Command", "Action"],
                [
                    ["? (empty prompt)", "Show this shortcuts menu immediately"],
                    ["Alt+M | Shift+Tab", "Cycle execution mode (plan → assisted → autonomous)"],
                    ["Ctrl+T", "Open UI color theme selector"],
                    ["Ctrl+K", "Open API keys manager"],
                    ["Ctrl+L | /clear", "Stop all tasks, clear conversation, and start a new one"],
                    ["/", "Open interactive slash command menu"],
                    ["Ctrl+C", "Abort active task (press twice within 2s to exit)"],
                    ["Ctrl+D", "Exit AZEROX"],
                    ["/mode", "Select execution mode"],
                    ["/models | /provider", "Select AI model or provider"],
                    ["/skills", "Manage installed skills"],
                    ["/setup", "Open graphical API key setup"],
                    ["/usage", "Show token & cost usage"],
                ],
            )
            return True
        if text.startswith("/"):
            return await self._handle_slash(text)
        await self.run_prompt(text)
        return True

    async def stop_all_tasks(self) -> int:
        """Cancel all running tasks and drain any queued prompts. Returns count stopped."""
        stopped = 0
        self._clearing = True
        try:
            if self._task_queue is not None:
                while not self._task_queue.empty():
                    try:
                        self._task_queue.get_nowait()
                        self._task_queue.task_done()
                        stopped += 1
                    except asyncio.QueueEmpty:
                        break

            to_cancel: list[asyncio.Task[object]] = []
            if self._current_run_task is not None and not self._current_run_task.done():
                to_cancel.append(self._current_run_task)
            for task in list(self._active_tasks):
                if not task.done() and task not in to_cancel:
                    to_cancel.append(task)

            for task in to_cancel:
                task.cancel()
                stopped += 1

            if to_cancel:
                await asyncio.gather(*to_cancel, return_exceptions=True)
        finally:
            self._clearing = False
        return stopped

    async def run_prompt(self, prompt: str) -> None:
        from rich.live import Live

        start = time.monotonic()
        last_step_status: dict[int, str] = {}
        last_activity_role: str | None = None
        monitor = PipelineMonitor(
            border_style=self.ui.palette["border"],
            accent_style=self.ui.palette["accent"],
            primary_style=self.ui.palette["primary"],
        )
        live_ref: dict[str, Live | None] = {"live": None}

        def _refresh_live() -> None:
            lv = live_ref["live"]
            if lv is not None:
                lv.update(monitor.render(), refresh=True)

        def _on_activity(role: str, message: str) -> None:
            nonlocal last_activity_role
            rkey = role.strip().upper()
            norm = role.strip().lower()
            if not norm:
                return
            if self.ui.is_interactive:
                msg = message.strip() or f"{norm} active"
                if msg.startswith("Running on "):
                    return
                monitor.add_event(norm, msg)
                if rkey in ("ANALYZER", "PLANNER", "VERIFIER"):
                    done_words = ("understood", "classified", "created", "generated", "passed", "complete")
                    st = "done" if any(w in msg.lower() for w in done_words) else "running"
                    monitor.set_stage(rkey, msg, st)
                _refresh_live()
                return
            if norm == last_activity_role:
                return
            last_activity_role = norm
            self.ui.print_activity(norm)

        def _on_checklist(steps: list[tuple[str, str, str]]) -> None:
            if self.ui.is_interactive:
                for st in monitor.stages:
                    if st["role"] in ("ANALYZER", "PLANNER") and st["status"] == "running":
                        st["status"] = "done"
                monitor.sync_steps(steps)
                _refresh_live()
                return
            changed: list[tuple[str, str, str]] = []
            for idx, (role, title, status) in enumerate(steps):
                if status == "pending":
                    continue
                if last_step_status.get(idx) != status:
                    last_step_status[idx] = status
                    changed.append((role, title, status))
            if changed:
                self.ui.print_step_checklist(changed)

        patches_before = len(self.patches.history)
        loop = asyncio.get_running_loop()
        active_task = asyncio.create_task(
            self.orchestrator.execute_goal(
                prompt,
                session_id=self.session_id,
                on_activity=_on_activity,
                on_checklist=_on_checklist,
            )
        )
        self._active_tasks.add(active_task)
        sigint_installed = False
        old_termios = None
        stdin_fd: int | None = None
        if sys.stdin.isatty():
            try:
                stdin_fd = sys.stdin.fileno()
                old_termios = termios.tcgetattr(stdin_fd)
                new_termios = list(old_termios)
                new_termios[3] = new_termios[3] & ~termios.ECHOCTL
                termios.tcsetattr(stdin_fd, termios.TCSANOW, new_termios)
            except Exception:
                old_termios = None
        try:
            loop.add_signal_handler(signal.SIGINT, active_task.cancel)
            sigint_installed = True
        except (NotImplementedError, RuntimeError, ValueError):
            pass

        try:
            if self.ui.is_interactive:
                with Live(monitor.render(), console=self.ui.console, auto_refresh=False, transient=False) as live:
                    live_ref["live"] = live
                    report = await active_task
                    live.update(monitor.render(), refresh=True)
            else:
                report = await active_task
        except (asyncio.CancelledError, KeyboardInterrupt):
            if not active_task.done():
                active_task.cancel()
                try:
                    await active_task
                except (asyncio.CancelledError, Exception):
                    pass
            if not self._clearing:
                self.ui.print_info("Task aborted (Ctrl+C).")
            return
        finally:
            self._active_tasks.discard(active_task)
            if old_termios is not None and stdin_fd is not None:
                try:
                    termios.tcsetattr(stdin_fd, termios.TCSANOW, old_termios)
                except Exception:
                    pass
            if sigint_installed:
                try:
                    loop.remove_signal_handler(signal.SIGINT)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass

        elapsed = round(time.monotonic() - start, 2)
        title = f"AZEROX • {elapsed}s" if report.success else f"AZEROX • FAILED ({elapsed}s)"
        self.ui.print_markdown(title, report.summary)
        seen_paths: dict[str, tuple[str, Path, bool]] = {}
        for ch in self.patches.history[patches_before:]:
            if ch.rel_path not in seen_paths:
                seen_paths[ch.rel_path] = (ch.rel_path, ch.path, ch.previous_content is None)
        if seen_paths:
            self.ui.print_file_links(list(seen_paths.values()))
        self.ui.console.print(
            f"  [az.muted]{report.total_usage.total_tokens} tokens • "
            f"${report.total_usage.cost_usd:.4f} • {report.task_id}[/]"
        )

    async def _handle_slash(self, line: str) -> bool:
        parts = line.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd == "/exit":
            self.ui.print_info("Goodbye.")
            return False

        if cmd == "/clear":
            stopped = await self.stop_all_tasks()
            self.orchestrator.clear_history()
            self.approvals.pending.clear()
            try:
                self.session_id = await self.store.create_session(
                    str(self.workspace),
                    self.config.execution_mode.value,
                    self.config.default_provider,
                    self.config.default_model,
                )
            except Exception:
                await self.store.initialize()
                self.session_id = await self.store.create_session(
                    str(self.workspace),
                    self.config.execution_mode.value,
                    self.config.default_provider,
                    self.config.default_model,
                )
            self.ui.clear()
            self.ui.print_banner(self.config, self.workspace)
            if stopped:
                self.ui.print_info(
                    f"Stopped {stopped} task(s), cleared conversation, and started new session {self.session_id}."
                )
            else:
                self.ui.print_info(f"Cleared conversation and started new session {self.session_id}.")
            return True

        if cmd == "/help":
            rows = [[k, v] for k, v in SLASH_COMMANDS.items()]
            self.ui.print_table("AZEROX Commands", ["Command", "Description"], rows)
            return True

        if cmd == "/init":
            proj_cfg = self.workspace / PROJECT_CONFIG_NAME
            save_config(self.config, path=proj_cfg)
            summary = self.scanner.summarize()
            self.ui.print_info(f"Initialized {proj_cfg}")
            self.ui.print_markdown(
                "Workspace Summary",
                f"- **Root**: `{summary.root}`\n"
                f"- **Git Repo**: {summary.is_git_repo}\n"
                f"- **Files Indexed**: {summary.file_count}\n"
                f"- **Languages**: {', '.join(summary.languages) or 'None'}\n"
                f"- **Frameworks**: {', '.join(summary.frameworks) or 'None'}",
            )
            return True

        if cmd == "/status":
            git_clean = self.scanner.is_git_clean()
            usage = await self.store.get_usage_summary(self.session_id)
            self.ui.print_table(
                "AZEROX Status",
                ["Setting", "Value"],
                [
                    ["Version", __version__],
                    ["Session ID", self.session_id],
                    ["Workspace", str(self.workspace)],
                    ["Git Clean", str(git_clean) if git_clean is not None else "Not a git repo"],
                    ["Provider", self.config.default_provider],
                    ["Model", self.config.default_model],
                    ["Mode", self.config.execution_mode.value],
                    ["Agents Enabled", f"{len(self.config.enabled_agents())}/{len(self.config.agents)}"],
                    ["Max Parallel", str(self.config.max_parallel_agents)],
                    ["Session Tokens", str(usage["total_tokens"])],
                    ["Session Cost", f"${usage['cost_usd']:.4f}"],
                ],
            )
            return True

        if cmd == "/provider":
            if not args:
                providers = [(n, p) for n, p in sorted(self.registry.all_providers().items()) if n != "auto"]
                options = [
                    (
                        "auto",
                        "auto",
                        f"AUTO • {'active' if self.config.default_provider == 'auto' else 'auto-select best provider & model per task'}",
                    )
                ] + [
                    (
                        name,
                        name,
                        f"{prov.category.value} • {'active' if name == self.config.default_provider else 'available'}",
                    )
                    for name, prov in providers
                ]
                selected = await self.ui.select_option(
                    "Select Active Provider",
                    options,
                    current=self.config.default_provider,
                )
                if selected is not None:
                    args = [selected]
                else:
                    rows = [
                        [
                            "auto",
                            "auto",
                            "active" if self.config.default_provider == "auto" else "available",
                        ]
                    ] + [
                        [
                            prov.category.value,
                            name,
                            "active" if name == self.config.default_provider else "available",
                        ]
                        for name, prov in providers
                    ]
                    self.ui.print_table("Configured Providers", ["Category", "Provider", "Status"], rows)
                    return True
            target = args[0].lower()
            if target == "auto":
                self.config.default_provider = "auto"
                self.config.default_model = "auto"
                self._refresh_gateway()
                save_config(self.config, config_dir=self.config_dir)
                self._redraw_top_banner()
                self.ui.print_info("Switched provider to auto (auto-selecting best provider & model per task).")
                return True
            if self.registry.get(target) is None:
                self.ui.print_error(f"Unknown or disabled provider: {target}")
                return True
            self.config.default_provider = target
            prov_cfg = self.config.providers.get(target)
            if prov_cfg and prov_cfg.default_model:
                self.config.default_model = prov_cfg.default_model
            self._refresh_gateway()
            save_config(self.config, config_dir=self.config_dir)
            self._redraw_top_banner()
            self.ui.print_info(f"Switched provider to {target} (model: {self.config.default_model})")
            return True

        if cmd in ("/models", "/model"):
            await self._handle_models(args)
            return True

        if cmd == "/all-models":
            await self._handle_models(["all"])
            return True

        if cmd in ("/keys", "/key"):
            await self._handle_keys(args)
            return True

        if cmd == "/setup":
            await self._handle_keys(["gui"])
            return True

        if cmd == "/agents":
            await self._handle_agents(args)
            return True

        if cmd == "/skills":
            await self._handle_skills(args)
            return True

        if cmd == "/mcp":
            await self._handle_mcp(args)
            return True

        if cmd == "/tasks":
            tasks = await self.store.list_tasks(self.session_id)
            rows = [[t["id"], t["status"], t["title"][:60], t["updated_at"][:19]] for t in tasks]
            self.ui.print_table("Tasks", ["ID", "Status", "Title", "Updated"], rows or [["-", "-", "No tasks yet", "-"]])
            return True

        if cmd == "/plan":
            self.config.execution_mode = ExecutionMode.PLAN
            self._refresh_gateway()
            if args:
                nodes = await self.orchestrator.plan_goal(" ".join(args), on_activity=self.ui.print_activity)
                self.ui.print_step_checklist([(n.role, n.title, "pending") for n in nodes])
            else:
                self.ui.print_info("Switched to PLAN mode (read-only; no mutations allowed).")
            return True

        if cmd == "/mode":
            if not args:
                mode_options = [
                    (
                        ExecutionMode.PLAN.value,
                        "PLAN",
                        "Read-only inspection and planning; no file mutations",
                    ),
                    (
                        ExecutionMode.ASSISTED.value,
                        "ASSISTED",
                        "Prompts for approval before edits or risky commands",
                    ),
                    (
                        ExecutionMode.AUTONOMOUS.value,
                        "AUTONOMOUS",
                        "Executes bounded tasks automatically (confirms critical)",
                    ),
                ]
                selected = await self.ui.select_option(
                    "Select Execution Mode",
                    mode_options,
                    current=self.config.execution_mode.value,
                )
                if selected is None:
                    self.ui.print_info(
                        f"Current mode: {self.config.execution_mode.value}. Usage: /mode <plan|assisted|autonomous>"
                    )
                    return True
                args = [selected]
            elif args[0].lower() not in ("plan", "assisted", "autonomous"):
                self.ui.print_info(f"Current mode: {self.config.execution_mode.value}. Usage: /mode <plan|assisted|autonomous>")
                return True
            self.config.execution_mode = ExecutionMode(args[0].lower())
            self._refresh_gateway()
            save_config(self.config, config_dir=self.config_dir)
            self.ui.print_info(f"Execution mode set to {self.config.execution_mode.value.upper()}")
            return True

        if cmd == "/theme":
            if not args:
                theme_options = [
                    (
                        key,
                        f"{meta['label']} ({key})",
                        meta["desc"],
                    )
                    for key, meta in UI_THEMES.items()
                ]
                selected = await self.ui.select_option(
                    "Select UI Color Theme",
                    theme_options,
                    current=self.ui.theme_variant,
                )
                if selected is None:
                    avail = ", ".join(UI_THEMES.keys())
                    self.ui.print_info(f"Active UI theme: {self.ui.theme_variant} (available: {avail})")
                    return True
                args = [selected]
            target_theme = args[0].lower()
            if target_theme not in UI_THEMES:
                self.ui.print_error(f"Unknown theme '{target_theme}'. Available: {', '.join(UI_THEMES.keys())}")
                return True
            self.ui.set_theme(target_theme)
            self.config.theme = target_theme
            save_config(self.config, config_dir=self.config_dir)
            self._redraw_top_banner()
            self.ui.print_info(f"Switched UI theme to {UI_THEMES[target_theme]['label']} ({target_theme})")
            return True

        if cmd == "/approve":
            self.approvals.pending.clear()
            self.config.execution_mode = ExecutionMode.ASSISTED
            self._refresh_gateway()
            self.ui.print_info("Cleared pending queue and ensured ASSISTED approval mode.")
            return True

        if cmd == "/reject":
            count = len(self.approvals.pending)
            self.approvals.pending.clear()
            self.ui.print_info(f"Rejected and cleared {count} pending request(s).")
            return True

        if cmd == "/diff":
            patch_diff = self.patches.combined_diff()
            if patch_diff:
                self.ui.print_diff(patch_diff)
            else:
                res = await run_command_async(["git", "diff"], self.workspace, timeout_seconds=15)
                self.ui.print_diff(res.stdout)
            return True

        if cmd == "/test":
            test_cmd = " ".join(args) if args else f"{sys.executable} -m pytest"
            self.ui.print_activity("TESTER", f"Running `{test_cmd}`")
            res = await run_command_async(test_cmd, self.workspace, timeout_seconds=self.config.command_timeout_seconds)
            self.ui.print_markdown("Test Output", f"```text\n{res.stdout}\n{res.stderr}\n```")
            return True

        if cmd == "/grep":
            if not args:
                self.ui.print_error("Usage: /grep <query>")
                return True
            res = await self.toolbox.execute("search_code", {"query": " ".join(args)}, agent_name="cli")
            self.ui.print_markdown(f"Search: {' '.join(args)}", f"```text\n{res.output}\n```")
            return True

        if cmd == "/read":
            if not args:
                self.ui.print_error("Usage: /read <path> [start_line] [end_line]")
                return True
            payload: dict[str, object] = {"path": args[0]}
            if len(args) >= 2 and args[1].isdigit():
                payload["start_line"] = int(args[1])
            if len(args) >= 3 and args[2].isdigit():
                payload["end_line"] = int(args[2])
            res = await self.toolbox.execute("read_file", payload, agent_name="cli")
            if res.ok:
                self.ui.print_markdown(args[0], f"```text\n{res.output}\n```")
            else:
                self.ui.print_error(res.error)
            return True

        if cmd == "/git":
            sub = args[0].lower() if args else "status"
            if sub == "log":
                res = await self.toolbox.execute("git_log", {"limit": 15}, agent_name="cli")
                self.ui.print_markdown("Git Log", f"```text\n{res.output or res.error}\n```")
            elif sub == "branch":
                res = await run_command_async(["git", "branch", "-vv"], self.workspace, timeout_seconds=15)
                self.ui.print_markdown("Git Branches", f"```text\n{res.stdout or res.stderr}\n```")
            elif sub == "diff":
                res = await run_command_async(["git", "diff"], self.workspace, timeout_seconds=15)
                self.ui.print_diff(res.stdout)
            else:
                res = await self.toolbox.execute("git_status", {}, agent_name="cli")
                self.ui.print_markdown("Git Status", f"```text\n{res.output or res.error}\n```")
            return True

        if cmd == "/lint":
            self.ui.print_activity("LINTER", "Running workspace lint / syntax checks")
            res = await self.toolbox.execute("run_linter", {}, agent_name="cli")
            self.ui.print_markdown("Lint Results", f"```text\n{res.output}\n{res.error}\n```")
            return True

        if cmd == "/debug":
            if not args:
                self.ui.print_error("Usage: /debug <traceback, error, or issue description>")
                return True
            debugger = ROLE_AGENT_CLASSES[AgentRole.DEBUGGER](self.router, self.toolbox)
            try:
                res = await debugger.run(" ".join(args), on_activity=self.ui.print_activity)
                self.ui.print_markdown("Debugger Analysis", res.output)
            except Exception as exc:
                self.ui.print_error(f"Debugger unavailable ({exc}).")
            return True

        if cmd == "/docs":
            topic = " ".join(args) if args else "Generate or update project documentation based on the current workspace."
            docs_agent = ROLE_AGENT_CLASSES[AgentRole.DOCS](self.router, self.toolbox)
            try:
                res = await docs_agent.run(topic, on_activity=self.ui.print_activity)
                self.ui.print_markdown("Documentation Output", res.output)
            except Exception as exc:
                self.ui.print_error(f"Docs agent unavailable ({exc}).")
            return True

        if cmd == "/export":
            out_name = args[0] if args else f"azerox_session_{self.session_id}.md"
            tasks = await self.store.list_tasks(self.session_id)
            usage = await self.store.get_usage_summary(self.session_id)
            lines = [
                f"# AZEROX Session Export ({self.session_id})",
                f"- Workspace: `{self.workspace}`",
                f"- Provider/Model: `{self.config.default_provider}/{self.config.default_model}`",
                f"- Tokens: {usage['total_tokens']} | Est. Cost: ${usage['cost_usd']:.4f}",
                "",
                "## Tasks",
            ]
            for t in tasks:
                lines.append(f"### {t['title']} ({t['status']})\n{t['report']}\n")
            res = await self.toolbox.execute("write_file", {"path": out_name, "content": "\n".join(lines)}, agent_name="cli")
            if res.ok:
                self.ui.print_info(f"Exported session report to {out_name}")
            else:
                self.ui.print_error(res.error)
            return True

        if cmd == "/review":
            agent_cls = ROLE_AGENT_CLASSES[AgentRole.REVIEWER]
            reviewer = agent_cls(self.router, self.toolbox)
            diff_text = self.patches.combined_diff()
            prompt = f"Review the following diff or workspace changes:\n{diff_text or 'Inspect workspace files.'}"
            try:
                res = await reviewer.run(prompt, on_activity=self.ui.print_activity)
                self.ui.print_markdown("Code Review", res.output)
            except Exception as exc:
                self.ui.print_error(f"Reviewer unavailable ({exc}). Run /doctor to check provider.")
            return True

        if cmd == "/security":
            self.ui.print_activity("SECURITY", "Running defensive static & secret scan (authorized local workspace)")
            sec = SecurityScanner(self.workspace, excluded_dirs=self.config.excluded_dirs)
            report = sec.scan()
            counts = report.counts_by_severity()
            self.ui.console.print(
                f"Scanned [bold]{report.files_scanned}[/] files — "
                f"CRITICAL: {counts['CRITICAL']}, HIGH: {counts['HIGH']}, "
                f"MEDIUM: {counts['MEDIUM']}, LOW: {counts['LOW']}"
            )
            if report.findings:
                rows = [
                    [f.severity, f.category, f"{f.file}:{f.line}", f.title, f.remediation]
                    for f in report.findings[:30]
                ]
                self.ui.print_table(
                    "Security Findings",
                    ["Severity", "Category", "Location", "Title", "Remediation"],
                    rows,
                )
            else:
                self.ui.print_info("No static or secret findings detected.")
            return True

        if cmd == "/cost":
            await self._handle_usage(["costs"])
            return True

        if cmd == "/usage":
            await self._handle_usage(args)
            return True

        if cmd == "/tokens":
            await self._handle_tokens(args)
            return True

        if cmd == "/history":
            sessions = await self.store.list_sessions()
            rows = [[s["id"], s["provider"], s["model"], s["mode"], s["updated_at"][:19]] for s in sessions]
            self.ui.print_table("Session History", ["ID", "Provider", "Model", "Mode", "Updated"], rows or [["-", "-", "-", "-", "-"]])
            return True

        if cmd == "/resume":
            if not args:
                sessions = await self.store.list_sessions(limit=10)
                if sessions:
                    sess_options = [
                        (
                            s["id"],
                            s["id"],
                            f"{s['provider']}/{s['model']} • {s['mode']} • {s['updated_at'][:19]}",
                        )
                        for s in sessions
                    ]
                    selected = await self.ui.select_option(
                        "Select Session to Resume",
                        sess_options,
                        current=self.session_id,
                    )
                    if selected is not None:
                        args = [selected]
            if not args:
                self.ui.print_error("Usage: /resume <session_id>")
                return True
            sess = await self.store.get_session(args[0])
            if not sess:
                self.ui.print_error(f"Session '{args[0]}' not found.")
                return True
            self.session_id = sess["id"]
            self.ui.print_info(f"Resumed session {self.session_id} ({sess['provider']}/{sess['model']})")
            return True

        if cmd == "/undo":
            reverted = self.patches.undo_last()
            if reverted is None:
                self.ui.print_info("Nothing to undo.")
            else:
                self.ui.print_info(f"Reverted changes to {reverted.rel_path}")
            return True

        if cmd == "/open":
            await self._handle_open(args)
            return True

        if cmd == "/config":
            if not args:
                self.ui.print_markdown("Active Config", f"```json\n{self.config.model_dump_json(indent=2)}\n```")
                return True
            if args[0] == "mode" and len(args) >= 2:
                self.config.execution_mode = ExecutionMode(args[1].lower())
                self._refresh_gateway()
                self.ui.print_info(f"Execution mode set to {self.config.execution_mode.value}")
                return True
            if args[0] == "save":
                saved = save_config(self.config, config_dir=self.config_dir)
                self.ui.print_info(f"Saved config to {saved}")
                return True
            self.ui.print_error("Usage: /config | /config mode <plan|assisted|autonomous> | /config save")
            return True

        if cmd == "/doctor":
            await self._handle_doctor()
            return True

        self.ui.print_error(f"Unknown command: {cmd}. Type /help for available commands.")
        return True

    async def _handle_models(self, args: list[str]) -> None:
        category_aliases = {
            "local": ProviderCategory.LOCAL_MODEL,
            "local_model": ProviderCategory.LOCAL_MODEL,
            "cloud": ProviderCategory.API_CLOUD,
            "api": ProviderCategory.API_CLOUD,
            "api_cloud": ProviderCategory.API_CLOUD,
            "other": ProviderCategory.OTHER_PROVIDER,
            "other_provider": ProviderCategory.OTHER_PROVIDER,
        }

        if len(args) >= 2 and self.registry.get(args[0].lower()) is not None:
            self.config.default_provider = args[0].lower()
            self.config.default_model = args[1]
            self._refresh_gateway()
            self.ui.print_info(f"Switched to {self.config.default_provider}/{self.config.default_model}")
            return

        selected_cat: ProviderCategory | None = None
        target_provider: str | None = None
        show_all = False
        if args:
            arg0 = args[0].lower()
            if arg0 in ("all", "--all"):
                show_all = True
            elif arg0 in category_aliases:
                selected_cat = category_aliases[arg0]
            elif self.registry.get(arg0) is not None:
                target_provider = arg0
            elif not arg0.startswith("--"):
                self.config.default_model = args[0]
                self._refresh_gateway()
                save_config(self.config, config_dir=self.config_dir)
                self._redraw_top_banner()
                self.ui.print_info(f"Default model set to {self.config.default_model}")
                return
        elif self.config.default_provider == "auto":
            target_provider = "auto"
        elif self.registry.get(self.config.default_provider) is not None:
            target_provider = self.config.default_provider

        ordered_categories = (
            [selected_cat]
            if selected_cat is not None
            else [ProviderCategory.LOCAL_MODEL, ProviderCategory.API_CLOUD, ProviderCategory.OTHER_PROVIDER]
        )

        # Build categorized MODELS rows for the specified/active provider (or all if requested)
        cat_rows: dict[ProviderCategory, list[list[str]]] = {c: [] for c in ordered_categories}
        model_options: list[tuple[str, str, str]] = []
        if target_provider == "auto":
            model_options.append(
                (
                    "auto::auto",
                    "auto/auto",
                    "AUTO • Auto-select best provider & model per task",
                )
            )
            providers_iter = []
        else:
            if target_provider is not None:
                model_options.append(
                    (
                        f"{target_provider}::auto",
                        f"{target_provider}/auto",
                        f"AUTO • Auto-select best model for {target_provider}",
                    )
                )
            else:
                model_options.append(
                    (
                        "auto::auto",
                        "auto/auto",
                        "AUTO • Auto-select best provider & model per task",
                    )
                )
            providers_iter = (
                [(target_provider, self.registry.get(target_provider))]
                if target_provider is not None and self.registry.get(target_provider) is not None
                else sorted(self.registry.all_providers().items())
            )
        max_per_provider = 50 if target_provider is not None else 12
        for name, prov in providers_iter:
            if prov is None or prov.category not in cat_rows:
                continue
            prov_cfg = self.config.providers.get(name)
            try:
                discovered = await prov.list_models()
                for m in discovered[:max_per_provider]:
                    active = "*" if (name == self.config.default_provider and m.id == self.config.default_model) else ""
                    model_options.append(
                        (
                            f"{name}::{m.id}",
                            f"{name}/{m.id}",
                            f"{prov.category.value} • ctx {m.capabilities.context_window} • live",
                        )
                    )
                    cat_rows[prov.category].append(
                        [
                            active,
                            name,
                            m.id,
                            "yes" if m.capabilities.tools else "no",
                            "yes" if m.capabilities.vision else "no",
                            str(m.capabilities.context_window),
                            "live",
                        ]
                    )
            except Exception:
                fallback_id = (prov_cfg.default_model if prov_cfg and prov_cfg.default_model else "-")
                active = "*" if (name == self.config.default_provider and fallback_id == self.config.default_model) else ""
                if fallback_id != "-":
                    model_options.append(
                        (
                            f"{name}::{fallback_id}",
                            f"{name}/{fallback_id}",
                            f"{prov.category.value} • configured (offline/no key)",
                        )
                    )
                cat_rows[prov.category].append(
                    [active, name, fallback_id, "-", "-", "-", "configured (offline/no key)"]
                )

        if (not args or target_provider is not None or show_all) and model_options:
            current_key = f"{self.config.default_provider}::{self.config.default_model}"
            title = (
                f"Select Model ({target_provider})"
                if target_provider
                else ("Select Model (All Providers)" if show_all else "Select Model")
            )
            selected = await self.ui.select_option(
                title,
                model_options,
                current=current_key,
            )
            if selected is not None and "::" in selected:
                sel_prov, sel_model = selected.split("::", 1)
                self.config.default_provider = sel_prov
                self.config.default_model = sel_model
                self._refresh_gateway()
                save_config(self.config, config_dir=self.config_dir)
                self._redraw_top_banner()
                self.ui.print_info(f"Switched to {sel_prov}/{sel_model}")
                return

        # Also include disabled/other providers like openai_compatible if not yet registered
        if target_provider is None and ProviderCategory.OTHER_PROVIDER in cat_rows and not cat_rows[ProviderCategory.OTHER_PROVIDER]:
            compat = self.config.providers.get("openai_compatible")
            if compat:
                cat_rows[ProviderCategory.OTHER_PROVIDER].append(
                    ["", "openai_compatible", compat.default_model or "local-model", "-", "-", "-", "disabled (enable in config)"]
                )

        for cat in ordered_categories:
            rows = cat_rows.get(cat, [])
            if target_provider is not None and not rows:
                continue
            self.ui.print_table(
                f"MODELS -> {target_provider or cat.value}",
                ["Active", "Provider", "Model ID", "Tools", "Vision", "Context", "Status"],
                rows or [["", "-", "-", "-", "-", "-", "No providers"]],
            )

    async def _handle_keys(self, args: list[str]) -> None:
        if not args:
            selected_action = await self.ui.select_option(
                "API Key Management",
                [
                    ("gui", "Open GUI Setup", "Graphical API Key & Provider Setup window"),
                    ("list", "List Keys", "Show configured vault and environment keys"),
                    ("add", "Add Key", "Store an encrypted API key in vault"),
                    ("test", "Test Keys", "Verify connectivity for configured providers"),
                    ("remove", "Remove Key", "Delete a stored key from vault"),
                ],
            )
            sub = selected_action or "list"
        else:
            sub = args[0].lower()
        if sub == "gui":
            try:
                changed = launch_key_setup_gui(self.config, self.vault, config_dir=self.config_dir)
            except RuntimeError as exc:
                self.ui.print_error(str(exc))
                return
            if changed:
                self._refresh_gateway()
                self._redraw_top_banner()
                self.ui.print_info(
                    f"Updated credentials/config (active: {self.config.default_provider}/{self.config.default_model})."
                )
            return

        if sub == "list":
            paid_set = {"openai", "anthropic", "deepseek", "mistral", "xai", "together", "perplexity", "fireworks"}
            free_set = {"gemini", "openrouter", "groq", "cerebras", "nvidia"}
            local_set = {"ollama"}

            def _tier_for(prov_name: str) -> str:
                p = prov_name.lower()
                if p in local_set:
                    return "LOCAL"
                cfg = self.config.providers.get(p)
                if cfg and cfg.base_url and any(h in cfg.base_url.lower() for h in ("127.0.0.1", "localhost", "0.0.0.0")):
                    return "LOCAL" if p == "ollama" else "CUSTOM"
                if p in free_set:
                    return "FREE"
                if p in paid_set:
                    return "PAID"
                return "CUSTOM"

            items_by_prov = {str(i["provider"]).lower(): i for i in self.vault.list_keys()}
            all_provs = sorted(set(PROVIDER_ENV_VARS.keys()) | set(self.config.providers.keys()) | set(items_by_prov.keys()))
            buckets: dict[str, list[list[str]]] = {"PAID": [], "FREE": [], "CUSTOM": [], "LOCAL": []}
            for pname in all_provs:
                tier = _tier_for(pname)
                info = items_by_prov.get(pname)
                if tier == "LOCAL":
                    pcfg = self.config.providers.get(pname)
                    buckets[tier].append(
                        [
                            pname,
                            "none required",
                            "local",
                            "enabled" if (pcfg is None or pcfg.enabled) else "disabled",
                            (pcfg.base_url or "http://127.0.0.1:11434") if pcfg else "http://127.0.0.1:11434",
                        ]
                    )
                elif info is not None:
                    buckets[tier].append(
                        [
                            str(info["provider"]),
                            str(info["masked_key"]),
                            str(info["source"]),
                            str(info["last_test_ok"]) if info["last_test_ok"] is not None else "untested",
                            str(info["last_status_msg"] or "-"),
                        ]
                    )
                else:
                    buckets[tier].append([pname, "<unset>", "-", "untested", "not configured"])

            for tier in ("PAID", "FREE", "CUSTOM", "LOCAL"):
                self.ui.print_table(
                    f"Keys • {tier}",
                    ["Provider", "Key", "Source", "Test OK", "Status"],
                    buckets[tier] or [["-", "-", "-", "-", "None"]],
                )
            return

        if sub == "add":
            custom_url: str | None = None
            custom_model: str | None = None
            if len(args) < 2:
                add_options: list[tuple[str, str, str]] = [
                    (p, p, f"Core • Env: {env}")
                    for p, env in sorted(PROVIDER_ENV_VARS.items())
                    if p not in CUSTOM_PROVIDER_PRESETS
                ]
                add_options.extend(
                    (p, f"{meta['label']} ({p})", f"Preset • {meta['base_url']}")
                    for p, meta in sorted(CUSTOM_PROVIDER_PRESETS.items())
                )
                add_options.append(("custom", "Custom OpenAI-Compatible Source", "Any base URL, model ID, and API key"))
                prov_choice = await self.ui.select_option("Select AI Source to Add Key", add_options)
                if not prov_choice:
                    self.ui.print_error(
                        "Usage: /keys add <provider> [base_url] [default_model] (or run /setup for GUI)"
                    )
                    return
                if prov_choice == "custom":
                    prov = self.ui.console.input("[bold]Source name (e.g. my-llm): [/]").strip().lower().replace(" ", "_")
                    custom_url = self.ui.console.input("[bold]Base URL (e.g. https://api.example.com/v1): [/]").strip()
                    custom_model = self.ui.console.input("[bold]Default model ID (optional, Enter for all/auto): [/]").strip() or "auto"
                    if not prov or not custom_url.startswith("http"):
                        self.ui.print_error("Invalid source name or base URL.")
                        return
                else:
                    prov = prov_choice
            else:
                prov = args[1].lower()
                if len(args) >= 3:
                    custom_url = args[2]
                if len(args) >= 4:
                    custom_model = args[3]

            self.ui.console.print(
                "[yellow]Notice:[/] Cloud API usage may incur separate charges from the provider."
            )
            secret = self.ui.prompt_secret(f"Enter API key for {prov} (input hidden): ")
            if not secret.strip():
                self.ui.print_error("Empty key; aborted.")
                return

            if prov in CUSTOM_PROVIDER_PRESETS and not custom_url:
                meta = CUSTOM_PROVIDER_PRESETS[prov]
                custom_url = meta["base_url"]
                custom_model = custom_model or meta["default_model"]

            if custom_url:
                self.config.providers[prov] = ProviderConfig(
                    enabled=True,
                    base_url=custom_url,
                    default_model=custom_model or "auto",
                )
                save_config(self.config, config_dir=self.config_dir)
            elif prov in self.config.providers:
                self.config.providers[prov].enabled = True

            self.vault.set_key(prov, secret.strip())
            self._refresh_gateway()
            self.ui.print_info(f"Saved key for {prov}. All {prov} models are accessible via /models {prov}.")
            self.ui.print_info(f"Encrypted and saved key for {prov} (vault permissions 0600).")
            return

        if sub == "remove":
            if len(args) < 2:
                stored = [i["provider"] for i in self.vault.list_keys() if i.get("source") == "vault"]
                if stored:
                    prov_choice = await self.ui.select_option(
                        "Select Provider Key to Remove",
                        [(str(p), str(p), "Stored in encrypted vault") for p in stored],
                    )
                    if prov_choice:
                        args = ["remove", prov_choice]
            if len(args) < 2:
                self.ui.print_error("Usage: /keys remove <provider>")
                return
            removed = self.vault.remove_key(args[1].lower())
            self._refresh_gateway()
            if removed:
                self.ui.print_info(f"Removed key for {args[1].lower()} from vault.")
            else:
                self.ui.print_error(f"No stored vault key for {args[1].lower()}.")
            return

        if sub == "test":
            all_known = sorted(set(PROVIDER_ENV_VARS.keys()) | set(self.config.providers.keys()) | {str(i["provider"]) for i in self.vault.list_keys()})
            targets = [args[1].lower()] if len(args) >= 2 else [p for p in all_known if p != "ollama" and self.vault.get_key(p)]
            if not targets:
                self.ui.print_info("No cloud keys found to test.")
                return
            rows: list[list[str]] = []
            for prov_name in targets:
                prov = self.registry.get(prov_name)
                if prov is None:
                    continue
                health = await prov.health_check()
                self.vault.record_test_result(prov_name, health.healthy, health.message)
                rows.append([prov_name, "OK" if health.healthy else "FAIL", f"{health.latency_ms or '-'} ms", health.message])
            self.ui.print_table("Credential Test Results", ["Provider", "Status", "Latency", "Details"], rows)
            return

        self.ui.print_error("Usage: /keys [gui|list|add <provider>|test [provider]|remove <provider>]")

    async def _handle_agents(self, args: list[str]) -> None:
        if not args:
            rows = []
            for role in AgentRole:
                decision = self.router.resolve(RoutingRequest(role=role))
                rows.append(
                    [
                        role.value,
                        "enabled" if self.config.agents[role.value].enabled else "disabled",
                        decision.provider_name,
                        decision.model,
                        DEFAULT_AGENT_DESCRIPTIONS[role][:60],
                    ]
                )
            self.ui.print_table(
                f"AZEROX Core Agents (10) + Catalog ({len(AGENT_CATALOG)})",
                ["Role", "State", "Provider", "Model", "Responsibility"],
                rows,
            )
            self.ui.print_info("Tip: /agents catalog | /agents search <query> | /agents run <id|slug> <prompt>")
            return

        action = args[0].lower()
        if action in ("catalog", "all", "list"):
            rows = [
                [
                    str(p.id),
                    p.name,
                    p.category,
                    p.base_role.value,
                    "enabled" if self.config.agents.get(p.slug, AgentConfig()).enabled else "disabled",
                ]
                for p in AGENT_CATALOG
            ]
            self.ui.print_table(
                f"AZEROX Agent Catalog ({len(AGENT_CATALOG)} Agents)",
                ["#", "Agent Name", "Category", "Core Role", "State"],
                rows,
            )
            return

        if action == "search" and len(args) >= 2:
            matches = search_agent_catalog(" ".join(args[1:]))
            rows = [[str(p.id), p.name, p.category, p.base_role.value, p.slug] for p in matches[:50]]
            self.ui.print_table(f"Agent Search ({len(matches)} matches)", ["#", "Name", "Category", "Role", "Slug"], rows)
            return

        if action == "run" and len(args) >= 3:
            profile = resolve_agent_profile(args[1])
            if profile is None:
                self.ui.print_error(f"Unknown agent '{args[1]}'. Try /agents search <name>.")
                return
            agent = CatalogAgent(profile, self.router, self.toolbox)
            res = await agent.run(" ".join(args[2:]), on_activity=self.ui.print_activity)
            self.ui.print_markdown(f"{profile.name} (#{profile.id})", res.output)
            return

        if action in ("enable", "disable") and len(args) >= 2:
            target = args[1].lower()
            if target in self.config.agents:
                self.config.agents[target].enabled = action == "enable"
                self.ui.print_info(f"Agent '{target}' {action}d.")
                return
            profile = resolve_agent_profile(target)
            if profile is not None:
                cfg = self.config.agents.setdefault(profile.slug, AgentConfig())
                cfg.enabled = action == "enable"
                self.ui.print_info(f"Catalog agent '{profile.name}' (#{profile.id}) {action}d.")
                return
            self.ui.print_error(f"Unknown agent: {args[1]}")
            return

        if action == "model" and len(args) >= 3:
            target, model_name = args[1].lower(), args[2]
            if target in self.config.agents:
                self.config.agents[target].model = model_name
                self.ui.print_info(f"Assigned model '{model_name}' to agent '{target}'.")
                return
            profile = resolve_agent_profile(target)
            if profile is not None:
                cfg = self.config.agents.setdefault(profile.slug, AgentConfig())
                cfg.model = model_name
                self.ui.print_info(f"Assigned model '{model_name}' to '{profile.name}' (#{profile.id}).")
                return
            self.ui.print_error(f"Unknown agent: {args[1]}")
            return

        self.ui.print_error(
            "Usage: /agents | /agents catalog | /agents search <q> | /agents enable|disable <id|role> | /agents model <id|role> <model> | /agents run <id|slug> <prompt>"
        )

    async def _handle_open(self, args: list[str]) -> None:
        import os
        import subprocess

        edit_mode = False
        ext_mode = False
        path_parts: list[str] = []
        for a in args:
            if a in ("--edit", "-e"):
                edit_mode = True
            elif a in ("--ext", "--external"):
                ext_mode = True
            else:
                path_parts.append(a)

        raw_target = " ".join(path_parts).strip()
        if not raw_target:
            options: list[tuple[str, str, str]] = []
            seen: set[str] = set()
            for ch in reversed(self.patches.history):
                if ch.rel_path not in seen and ch.path.is_file():
                    seen.add(ch.rel_path)
                    tag = "created" if ch.previous_content is None else "edited"
                    options.append((ch.rel_path, ch.rel_path, f"{tag} in this session"))
            if not options:
                for p in sorted(self.scanner.iter_files())[:30]:
                    rel = str(p.relative_to(self.workspace.resolve()))
                    if rel not in seen:
                        seen.add(rel)
                        options.append((rel, rel, "workspace file"))
            if not options:
                self.ui.print_info("No files found to open.")
                return
            selected = await self.ui.select_option("Open File in Terminal", options)
            if not selected:
                return
            raw_target = selected

        try:
            target = resolve_workspace_path(self.workspace, raw_target)
        except Exception as exc:
            self.ui.print_error(str(exc))
            return

        if not target.is_file():
            self.ui.print_error(f"File not found: {raw_target}")
            return

        rel = str(target.relative_to(self.workspace.resolve()))
        if edit_mode:
            editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or shutil.which("nano") or shutil.which("vi")
            if not editor:
                self.ui.print_error("No terminal editor found ($EDITOR, nano, or vi).")
                return
            subprocess.run([editor, str(target)], check=False)
            return

        if ext_mode:
            opener = shutil.which("xdg-open") or shutil.which("open")
            if not opener:
                self.ui.print_error("No external opener found (xdg-open or open).")
                return
            subprocess.Popen([opener, str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.ui.print_info(f"Opened {rel} externally.")
            return

        content = target.read_text(encoding="utf-8", errors="replace")
        self.ui.print_file_preview(target, rel, content)

    async def _handle_skills(self, args: list[str]) -> None:
        if not args:
            action_choice = await self.ui.select_option(
                "Installed Skills Manager",
                [
                    ("list", "List Installed Skills", "View all discovered skills and their status"),
                    ("install", "Install Skill", "Install a skill from a Git URL or local path"),
                    ("view", "Inspect Skill", "Read a skill's SKILL.md instructions"),
                    ("enable", "Enable Skill", "Enable a disabled skill"),
                    ("disable", "Disable Skill", "Disable a skill without deleting it"),
                    ("remove", "Remove User Skill", "Uninstall a skill from ~/.config/azerox/skills"),
                ],
            )
            sub = action_choice or "list"
        else:
            sub = args[0].lower()

        if sub == "list":
            skills = self.skills.list_skills()
            rows = [
                [
                    s.name,
                    s.source,
                    "enabled" if s.enabled else "disabled",
                    (s.description[:72] + "...") if len(s.description) > 75 else (s.description or "-"),
                ]
                for s in skills
            ]
            self.ui.print_table(
                f"Installed Skills ({len(skills)})",
                ["Name", "Source", "State", "Description"],
                rows or [["-", "-", "-", "No installed skills found"]],
            )
            return

        if sub == "search":
            query = " ".join(args[1:]).strip()
            matches = self.skills.search(query)
            rows = [
                [s.name, s.source, "enabled" if s.enabled else "disabled", s.description[:72]]
                for s in matches
            ]
            self.ui.print_table(
                f"Skills matching '{query}' ({len(matches)})",
                ["Name", "Source", "State", "Description"],
                rows or [["-", "-", "-", "No matching skills"]],
            )
            return

        if sub == "install":
            if len(args) < 2:
                raw_target = self.ui.console.input("[bold]Enter Git URL or local path: [/]").strip()
                if not raw_target:
                    self.ui.print_error("Usage: /skills install <local-path | https://github.com/...>")
                    return
            else:
                raw_target = " ".join(args[1:]).strip()
            raw_target = raw_target.lstrip("-> ").strip()
            try:
                if raw_target.startswith(("https://", "http://", "git@")):
                    installed_list = self.skills.install_from_git(raw_target)
                    names = ", ".join(s.name for s in installed_list)
                    self.ui.print_info(f"Installed {len(installed_list)} skill(s) from Git: {names}")
                else:
                    src = Path(raw_target)
                    if not src.is_absolute():
                        src = (self.workspace / src).resolve()
                    installed = self.skills.install_from_path(src)
                    self.ui.print_info(f"Installed skill '{installed.name}' to {installed.path.parent}")
            except Exception as exc:
                self.ui.print_error(str(exc))
            return

        async def _pick_skill(title: str, only_source: str | None = None, only_enabled: bool | None = None) -> str | None:
            if len(args) >= 2:
                return args[1]
            pool = [
                s
                for s in self.skills.list_skills()
                if (only_source is None or s.source == only_source)
                and (only_enabled is None or s.enabled is only_enabled)
            ]
            if not pool:
                return None
            return await self.ui.select_option(
                title,
                [(s.name, s.name, f"{s.source} • {'enabled' if s.enabled else 'disabled'}") for s in pool],
            )

        if sub == "view":
            target = await _pick_skill("Select Skill to View")
            if not target:
                self.ui.print_error("Usage: /skills view <name>")
                return
            skill = self.skills.get_skill(target)
            if skill is None:
                self.ui.print_error(f"Skill '{target}' not found.")
                return
            self.ui.print_markdown(f"Skill: {skill.name} ({skill.source})", skill.read_instructions())
            return

        if sub in ("enable", "disable"):
            want = sub == "enable"
            target = await _pick_skill(f"Select Skill to {sub.title()}", only_enabled=not want)
            if not target:
                self.ui.print_error(f"Usage: /skills {sub} <name>")
                return
            updated = self.skills.set_enabled(target, want)
            if updated is None:
                self.ui.print_error(f"Skill '{target}' not found.")
                return
            self.ui.print_info(f"Skill '{updated.name}' {sub}d.")
            return

        if sub == "remove":
            target = await _pick_skill("Select User Skill to Remove", only_source="azerox")
            if not target:
                self.ui.print_error("Usage: /skills remove <name> (only user-installed skills in ~/.config/azerox/skills can be removed)")
                return
            if self.skills.remove(target):
                self.ui.print_info(f"Removed skill '{target}'.")
            else:
                self.ui.print_error(f"Cannot remove '{target}' (not found or not a user-installed skill).")
            return

        self.ui.print_error("Usage: /skills [list|search <q>|view <name>|enable <name>|disable <name>|install <path>|remove <name>]")

    async def _handle_mcp(self, args: list[str]) -> None:
        if not args:
            choice = await self.ui.select_option(
                "MCP Server Manager",
                [
                    ("list", "List MCP Servers", "Show configured MCP stdio/HTTP servers"),
                    ("add", "Add MCP Server", "Register a new MCP server in config"),
                    ("enable", "Enable MCP Server", "Enable a disabled MCP server"),
                    ("disable", "Disable MCP Server", "Disable an MCP server"),
                    ("remove", "Remove MCP Server", "Delete an MCP server from config"),
                ],
            )
            sub = choice or "list"
        else:
            sub = args[0].lower()

        if sub == "list":
            rows = [
                [
                    name,
                    "enabled" if cfg.enabled else "disabled",
                    cfg.url or f"{cfg.command} {' '.join(cfg.args)}".strip(),
                ]
                for name, cfg in sorted(self.config.mcp_servers.items())
            ]
            self.ui.print_table(
                f"Configured MCP Servers ({len(rows)})",
                ["Name", "State", "Endpoint / Command"],
                rows or [["-", "-", "No MCP servers configured. Use /mcp add <name> <command|url>"]],
            )
            return

        if sub == "add":
            if len(args) < 3:
                self.ui.print_error("Usage: /mcp add <name> <https://url | command> [args...]")
                return
            name = args[1].strip().lower()
            target = args[2].strip()
            if target.startswith(("http://", "https://")):
                self.config.mcp_servers[name] = MCPServerConfig(enabled=True, url=target)
            else:
                self.config.mcp_servers[name] = MCPServerConfig(enabled=True, command=target, args=args[3:])
            save_config(self.config, config_dir=self.config_dir)
            self.ui.print_info(f"Saved MCP server '{name}'.")
            return

        if sub in ("enable", "disable"):
            if len(args) < 2:
                self.ui.print_error(f"Usage: /mcp {sub} <name>")
                return
            name = args[1].strip().lower()
            if name not in self.config.mcp_servers:
                self.ui.print_error(f"Unknown MCP server: {name}")
                return
            self.config.mcp_servers[name].enabled = sub == "enable"
            save_config(self.config, config_dir=self.config_dir)
            self.ui.print_info(f"MCP server '{name}' {sub}d.")
            return

        if sub == "remove":
            if len(args) < 2:
                self.ui.print_error("Usage: /mcp remove <name>")
                return
            name = args[1].strip().lower()
            if self.config.mcp_servers.pop(name, None) is not None:
                save_config(self.config, config_dir=self.config_dir)
                self.ui.print_info(f"Removed MCP server '{name}'.")
            else:
                self.ui.print_error(f"Unknown MCP server: {name}")
            return

        self.ui.print_error("Usage: /mcp [list|add <name> <cmd|url> [args...]|enable <name>|disable <name>|remove <name>]")

    @staticmethod
    def _since_iso_for(period: str) -> str | None:
        from datetime import datetime, timedelta, timezone

        now = datetime.now(timezone.utc)
        if period == "today":
            return now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        if period == "week":
            return (now - timedelta(days=7)).isoformat()
        if period == "month":
            return (now - timedelta(days=30)).isoformat()
        return None

    async def _handle_usage(self, args: list[str]) -> None:
        import os
        from datetime import datetime, timezone
        from azerox.ui.key_gui import classify_provider_tier

        if not args:
            if self.ui.is_interactive and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
                try:
                    launch_usage_tokens_gui(
                        self.config,
                        self.store,
                        self.session_id,
                        initial_tab="usage",
                        workspace=self.workspace,
                        workspace_brief=self.orchestrator._workspace_brief(),
                        history_messages=self.orchestrator.history,
                    )
                    return
                except RuntimeError:
                    pass
            sub = "all"
        else:
            sub = args[0].lower()

        if sub == "gui":
            try:
                launch_usage_tokens_gui(
                    self.config,
                    self.store,
                    self.session_id,
                    initial_tab="usage",
                    workspace=self.workspace,
                    workspace_brief=self.orchestrator._workspace_brief(),
                    history_messages=self.orchestrator.history,
                )
            except RuntimeError as exc:
                self.ui.print_error(str(exc))
            return

        if sub in ("today", "week", "month", "all"):
            since_iso = self._since_iso_for(sub)
            ov = await self.store.get_usage_summary(None, since_iso=since_iso)
            self.ui.print_table(
                f"AZEROX Usage Overview ({sub})",
                ["Total Tokens", "Input", "Output", "Requests", "Local %", "Est. Cost", "Avg Latency"],
                [
                    [
                        f"{ov['total_tokens']:,}",
                        f"{ov['prompt_tokens']:,}",
                        f"{ov['completion_tokens']:,}",
                        str(ov["calls"]),
                        f"{ov['local_pct']}%",
                        f"${ov['cost_usd']:.4f}",
                        f"{ov['avg_latency_ms']:.0f}ms",
                    ]
                ],
            )
            by_ai = await self.store.get_usage_by_provider(None, since_iso=since_iso)
            rows = [
                [
                    classify_provider_tier(r["provider"], self.config),
                    f"{r['provider']}/{r['model']}",
                    str(r["calls"]),
                    f"{r['total_tokens']:,}",
                    "$0 (local)" if r["provider"].lower() == "ollama" else f"${r['cost_usd']:.4f}",
                ]
                for r in by_ai
            ]
            self.ui.print_table(
                "Provider & Model Usage",
                ["Tier", "Provider / Model", "Requests", "Tokens", "Est. Cost"],
                rows or [["-", "-", "0", "0", "$0.0000"]],
            )
            return

        if sub in ("providers", "models"):
            by_ai = await self.store.get_usage_by_provider(None)
            rows = [
                [
                    classify_provider_tier(r["provider"], self.config),
                    r["provider"],
                    r["model"],
                    str(r["calls"]),
                    f"{r['prompt_tokens']:,}",
                    f"{r['completion_tokens']:,}",
                    f"{r['total_tokens']:,}",
                    "$0 (local)" if r["provider"].lower() == "ollama" else f"${r['cost_usd']:.4f}",
                    f"{r['avg_latency_ms']:.0f}ms",
                ]
                for r in by_ai
            ]
            self.ui.print_table(
                f"Usage by {sub.title()}",
                ["Tier", "Provider", "Model", "Calls", "Input", "Output", "Total", "Est. Cost", "Avg Latency"],
                rows or [["-", "-", "-", "0", "0", "0", "0", "$0.0000", "0ms"]],
            )
            return

        if sub == "agents":
            by_ag = await self.store.get_usage_by_agent(None)
            rows = [
                [
                    r["agent_role"],
                    str(r["calls"]),
                    f"{r['prompt_tokens']:,}",
                    f"{r['completion_tokens']:,}",
                    f"{r['total_tokens']:,}",
                    f"${r['cost_usd']:.4f}",
                ]
                for r in by_ag
            ]
            self.ui.print_table(
                "Usage by Agent",
                ["Agent", "Calls", "Input", "Output", "Total", "Est. Cost"],
                rows or [["-", "0", "0", "0", "0", "$0.0000"]],
            )
            return

        if sub == "categories":
            by_cat = await self.store.get_usage_by_category(None)
            rows = [
                [r["category"], str(r["calls"]), f"{r['total_tokens']:,}", f"${r['cost_usd']:.4f}"]
                for r in by_cat
            ]
            self.ui.print_table(
                "Usage by Task Category",
                ["Category", "Calls", "Total Tokens", "Est. Cost"],
                rows or [["-", "0", "0", "$0.0000"]],
            )
            return

        if sub == "costs":
            ov = await self.store.get_usage_summary(None)
            by_ai = await self.store.get_usage_by_provider(None)
            rows = [
                [
                    r["provider"],
                    r["model"],
                    classify_provider_tier(r["provider"], self.config),
                    "$0.0000 (local hardware)" if r["provider"].lower() == "ollama" else f"${r['cost_usd']:.4f}",
                ]
                for r in by_ai
            ]
            self.ui.print_table(
                "Estimated API Costs (USD)",
                ["Provider", "Model", "Tier", "Estimated Cost"],
                rows or [["-", "-", "-", "$0.0000"]],
            )
            self.ui.print_info(
                f"Total estimated API cost: ${ov['cost_usd']:.4f} / ${self.config.cost_budget_usd:.2f} budget. "
                "Local models show $0 API fees (hardware/electricity not billed)."
            )
            return

        if sub == "limits":
            sess = await self.store.get_usage_summary(self.session_id)
            total = await self.store.get_usage_summary(None)
            self.ui.print_table(
                "Configured Budgets & Limits",
                ["Limit", "Used", "Configured Cap", "Remaining"],
                [
                    [
                        "Session Tokens",
                        f"{sess['total_tokens']:,}",
                        f"{self.config.token_budget:,}",
                        f"{max(0, self.config.token_budget - sess['total_tokens']):,}",
                    ],
                    [
                        "Total Cost (USD)",
                        f"${total['cost_usd']:.4f}",
                        f"${self.config.cost_budget_usd:.2f}",
                        f"${max(0.0, self.config.cost_budget_usd - total['cost_usd']):.4f}",
                    ],
                ],
            )
            return

        if sub == "history":
            hist = await self.store.list_usage_history(limit=25)
            rows = [
                [
                    str(h["created_at"])[:19],
                    f"{h['provider']}/{h['model']}",
                    str(h["agent_role"]),
                    str(h["prompt_tokens"] + h["completion_tokens"]) + ("*" if h.get("is_estimated") else ""),
                    f"${float(h['cost_usd']):.4f}",
                    str(h.get("status", "ok")),
                ]
                for h in hist
            ]
            self.ui.print_table(
                "Recent Usage History (* = estimated)",
                ["Timestamp", "Provider / Model", "Agent", "Tokens", "Cost", "Status"],
                rows or [["-", "-", "-", "0", "$0.0000", "-"]],
            )
            return

        if sub == "export":
            import csv
            import io
            import json

            fmt = args[1].lower() if len(args) >= 2 else "json"
            records = await self.store.list_usage_history(limit=1000)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            if fmt == "csv":
                buf = io.StringIO()
                writer = csv.DictWriter(
                    buf,
                    fieldnames=[
                        "id",
                        "created_at",
                        "session_id",
                        "task_id",
                        "agent_role",
                        "provider",
                        "model",
                        "prompt_tokens",
                        "completion_tokens",
                        "cost_usd",
                        "status",
                        "category",
                        "is_estimated",
                    ],
                )
                writer.writeheader()
                for r in records:
                    writer.writerow({k: r.get(k) for k in writer.fieldnames})
                out_name = f"azerox_usage_{ts}.csv"
                content = buf.getvalue()
            else:
                out_name = f"azerox_usage_{ts}.json"
                content = json.dumps(records, indent=2)
            res = await self.toolbox.execute("write_file", {"path": out_name, "content": content}, agent_name="cli")
            if res.ok:
                self.ui.print_info(f"Exported {len(records)} usage record(s) to {out_name}")
            else:
                self.ui.print_error(res.error)
            return

        if sub == "reset":
            scope = args[1].lower() if len(args) >= 2 else "session"
            deleted = await self.store.reset_usage(None if scope == "all" else self.session_id)
            self.ui.print_info(f"Cleared {deleted} usage record(s) ({scope}).")
            return

        self.ui.print_error(
            "Usage: /usage [today|week|month|all|providers|models|agents|categories|costs|limits|history|export [json|csv]|reset [session|all]]"
        )

    async def _handle_tokens(self, args: list[str]) -> None:
        import os

        if not args:
            if self.ui.is_interactive and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
                try:
                    launch_usage_tokens_gui(
                        self.config,
                        self.store,
                        self.session_id,
                        initial_tab="tokens",
                        workspace=self.workspace,
                        workspace_brief=self.orchestrator._workspace_brief(),
                        history_messages=self.orchestrator.history,
                    )
                    return
                except RuntimeError:
                    pass
            choice = await self.ui.select_option(
                "AZEROX Token & Context Inspector",
                [
                    ("gui", "Open Graphical Inspector", "Visual /usage & /tokens dashboard window"),
                    ("current", "Current Request & Context", "Input/output tokens and context utilization"),
                    ("prompt", "Prompt Breakdown", "System, history, and workspace context token estimates"),
                    ("context", "Context Window", "Context limit, used capacity, and remaining space"),
                    ("history", "Request History", "Per-request token counts in this session"),
                    ("agents", "Agent Breakdown", "Token usage per agent in this session"),
                    ("summary", "Session & Global Totals", "Summary across current and all sessions"),
                    ("reset", "Reset Session Usage", "Clear token usage for current session"),
                ],
            )
            sub = choice or "current"
        else:
            sub = args[0].lower()

        if sub == "gui":
            try:
                launch_usage_tokens_gui(
                    self.config,
                    self.store,
                    self.session_id,
                    initial_tab="tokens",
                    workspace=self.workspace,
                    workspace_brief=self.orchestrator._workspace_brief(),
                    history_messages=self.orchestrator.history,
                )
            except RuntimeError as exc:
                self.ui.print_error(str(exc))
            return

        ctx_window = 32768
        active_prov = self.config.default_provider
        active_model = self.config.default_model
        if active_prov == "auto":
            dec = self.router.resolve()
            active_prov, active_model = dec.provider_name, dec.model

        if sub in ("current", "breakdown"):
            hist = await self.store.list_usage_history(limit=5, session_id=self.session_id)
            sess = await self.store.get_usage_summary(self.session_id)
            latest = hist[0] if hist else None
            in_tok = int(latest["prompt_tokens"]) if latest else 0
            out_tok = int(latest["completion_tokens"]) if latest else 0
            tot_tok = in_tok + out_tok
            util_pct = round((sess["total_tokens"] / ctx_window) * 100.0, 1) if ctx_window else 0.0
            self.ui.print_table(
                f"Token Inspector • {active_prov}/{active_model}",
                ["Metric", "Latest Request", "Session Total"],
                [
                    ["Input / Prompt", f"{in_tok:,}", f"{sess['prompt_tokens']:,}"],
                    ["Output / Completion", f"{out_tok:,}", f"{sess['completion_tokens']:,}"],
                    ["Cached Input", str(latest.get("cached_tokens", 0) if latest else 0), f"{sess['cached_tokens']:,}"],
                    ["Reasoning", str(latest.get("reasoning_tokens", 0) if latest else 0), f"{sess['reasoning_tokens']:,}"],
                    ["Total Processed", f"{tot_tok:,}", f"{sess['total_tokens']:,}"],
                    ["Context Utilization", "-", f"{util_pct}% of {ctx_window:,}"],
                ],
            )
            if sub == "breakdown":
                by_ag = await self.store.get_usage_by_agent(self.session_id)
                rows = [
                    [r["agent_role"], str(r["calls"]), f"{r['prompt_tokens']:,}", f"{r['completion_tokens']:,}", f"{r['total_tokens']:,}"]
                    for r in by_ag
                ]
                self.ui.print_table(
                    "Session Token Breakdown by Agent",
                    ["Agent", "Calls", "Input", "Output", "Total"],
                    rows or [["-", "0", "0", "0", "0"]],
                )
            return

        if sub == "prompt":
            ws_brief = self.orchestrator._workspace_brief()
            hist_chars = sum(len(m.content) for m in self.orchestrator.history)
            ws_tok = max(1, len(ws_brief) // 4)
            hist_tok = hist_chars // 4
            sys_tok = 220
            self.ui.print_table(
                "Prompt Token Breakdown (Estimated)",
                ["Component", "Est. Tokens"],
                [
                    ["System & Role Discipline", str(sys_tok)],
                    ["Workspace Context", str(ws_tok)],
                    ["Conversation History", f"{hist_tok} ({len(self.orchestrator.history)} msgs)"],
                    ["Total Base Prompt", str(sys_tok + ws_tok + hist_tok)],
                ],
            )
            return

        if sub == "response":
            hist = await self.store.list_usage_history(limit=1, session_id=self.session_id)
            if not hist:
                self.ui.print_info("No responses recorded in this session yet.")
                return
            latest = hist[0]
            self.ui.print_info(
                f"Latest response ({latest['provider']}/{latest['model']}): "
                f"{latest['completion_tokens']} output tokens, {latest['prompt_tokens']} input tokens."
            )
            return

        if sub == "context":
            sess = await self.store.get_usage_summary(self.session_id)
            used = sess["total_tokens"]
            rem = max(0, ctx_window - used)
            pct = round((used / ctx_window) * 100.0, 1) if ctx_window else 0.0
            self.ui.print_table(
                f"Context Window • {active_prov}/{active_model}",
                ["Context Window", "Tokens Used", "Utilization", "Remaining"],
                [[f"{ctx_window:,}", f"{used:,}", f"{pct}%", f"{rem:,}"]],
            )
            return

        if sub == "history":
            hist = await self.store.list_usage_history(limit=20, session_id=self.session_id)
            rows = [
                [
                    str(h["created_at"])[:19],
                    f"{h['provider']}/{h['model']}",
                    str(h["agent_role"]),
                    str(h["prompt_tokens"]),
                    str(h["completion_tokens"]),
                    str(h["prompt_tokens"] + h["completion_tokens"]),
                ]
                for h in hist
            ]
            self.ui.print_table(
                f"Session Token History ({self.session_id})",
                ["Time", "Provider / Model", "Agent", "Input", "Output", "Total"],
                rows or [["-", "-", "-", "0", "0", "0"]],
            )
            return

        if sub == "agents":
            by_ag = await self.store.get_usage_by_agent(self.session_id)
            rows = [
                [r["agent_role"], str(r["calls"]), f"{r['prompt_tokens']:,}", f"{r['completion_tokens']:,}", f"{r['total_tokens']:,}"]
                for r in by_ag
            ]
            self.ui.print_table(
                f"Session Agent Tokens ({self.session_id})",
                ["Agent", "Calls", "Input", "Output", "Total"],
                rows or [["-", "0", "0", "0", "0"]],
            )
            return

        if sub == "estimate":
            sample = " ".join(args[1:]).strip()
            if not sample:
                self.ui.print_error('Usage: /tokens estimate "<text>"')
                return
            est = max(1, round(len(sample) / 4))
            self.ui.print_info(f"Estimated tokens: ~{est} ({len(sample)} chars, {len(sample.split())} words)")
            return

        if sub == "compare":
            sample = " ".join(args[1:]).strip() or "Sample prompt"
            est = max(1, round(len(sample) / 4))
            rows = []
            for p_name, p_cfg in sorted(self.config.providers.items()):
                if not p_cfg.enabled:
                    continue
                m_name = p_cfg.default_model or "-"
                rows.append([p_name, m_name, f"~{est}", f"{round((est / 32768) * 100, 2)}% of 32K"])
            self.ui.print_table("Model Token Comparison", ["Provider", "Default Model", "Est. Tokens", "Context Share"], rows)
            return

        if sub in ("summary", "all", "list", "model"):
            sess = await self.store.get_usage_summary(self.session_id)
            total = await self.store.get_usage_summary(None)
            self.ui.print_table(
                "Token & Budget Summary",
                ["Scope", "Prompt", "Completion", "Total Tokens", "Est. Cost", "Budget"],
                [
                    [
                        "Current Session",
                        str(sess["prompt_tokens"]),
                        str(sess["completion_tokens"]),
                        str(sess["total_tokens"]),
                        f"${sess['cost_usd']:.4f}",
                        f"{sess['total_tokens']}/{self.config.token_budget}",
                    ],
                    [
                        "All Sessions",
                        str(total["prompt_tokens"]),
                        str(total["completion_tokens"]),
                        str(total["total_tokens"]),
                        f"${total['cost_usd']:.4f}",
                        f"${total['cost_usd']:.2f}/${self.config.cost_budget_usd:.2f}",
                    ],
                ],
            )
            by_ai = await self.store.get_usage_by_provider(None)
            rows = [
                [
                    r["provider"],
                    r["model"],
                    str(r["calls"]),
                    str(r["prompt_tokens"]),
                    str(r["completion_tokens"]),
                    str(r["total_tokens"]),
                    f"${r['cost_usd']:.4f}",
                ]
                for r in by_ai
            ]
            self.ui.print_table(
                "Usage by AI Provider & Model",
                ["Provider", "Model", "Calls", "Prompt", "Completion", "Total", "Est. Cost"],
                rows or [["-", "-", "0", "0", "0", "0", "$0.0000"]],
            )
            return

        if sub == "session":
            by_ai = await self.store.get_usage_by_provider(self.session_id)
            rows = [
                [
                    r["provider"],
                    r["model"],
                    str(r["calls"]),
                    str(r["prompt_tokens"]),
                    str(r["completion_tokens"]),
                    str(r["total_tokens"]),
                    f"${r['cost_usd']:.4f}",
                ]
                for r in by_ai
            ]
            self.ui.print_table(
                f"Session Usage by AI ({self.session_id})",
                ["Provider", "Model", "Calls", "Prompt", "Completion", "Total", "Est. Cost"],
                rows or [["-", "-", "0", "0", "0", "0", "$0.0000"]],
            )
            return

        if sub == "budget":
            if len(args) < 2:
                self.ui.print_info(
                    f"Token budget: {self.config.token_budget} | Cost budget: ${self.config.cost_budget_usd:.2f}. "
                    "Usage: /tokens budget <tokens> [cost_usd]"
                )
                return
            try:
                new_tokens = int(args[1])
                if new_tokens < 1000:
                    raise ValueError("Token budget must be >= 1000")
                self.config.token_budget = new_tokens
                if len(args) >= 3:
                    self.config.cost_budget_usd = max(0.0, float(args[2]))
                save_config(self.config, config_dir=self.config_dir)
                self.ui.print_info(
                    f"Updated budget: {self.config.token_budget} tokens, ${self.config.cost_budget_usd:.2f} USD."
                )
            except ValueError as exc:
                self.ui.print_error(str(exc))
            return

        if sub == "reset":
            scope = args[1].lower() if len(args) >= 2 else "session"
            deleted = await self.store.reset_usage(None if scope == "all" else self.session_id)
            self.ui.print_info(f"Cleared {deleted} usage record(s) ({scope}).")
            return

        self.ui.print_error("Usage: /tokens [summary|session|budget <tokens> [cost_usd]|reset [session|all]]")

    async def _handle_doctor(self) -> None:
        checks: list[list[str]] = [
            ["Python", "OK", sys.version.split()[0]],
            ["Git", "OK" if shutil.which("git") else "MISSING", shutil.which("git") or "not in PATH"],
            ["Ollama CLI", "OK" if shutil.which("ollama") else "NOT INSTALLED", shutil.which("ollama") or "not in PATH"],
            ["Workspace", "OK" if self.workspace.is_dir() else "FAIL", str(self.workspace)],
            ["SQLite DB", "OK" if self.store.db_path.exists() else "PENDING", str(self.store.db_path)],
        ]
        healths = await self.registry.health_check_all()
        for name, h in healths.items():
            checks.append([f"Provider:{name}", "OK" if h.healthy else "UNAVAILABLE", h.message])
        self.ui.print_table("AZEROX Doctor", ["Check", "Status", "Details"], checks)

    async def repl(self) -> None:
        self.ui.print_banner(self.config, self.workspace)
        hist_dir = self.data_dir
        hist_dir.mkdir(parents=True, exist_ok=True)
        completer = SlashCommandCompleter(SLASH_COMMANDS)
        kb = KeyBindings()
        empty_prompt = Condition(lambda: session.default_buffer.text == "")

        @kb.add("?", filter=empty_prompt)
        def _instant_shortcuts(event) -> None:
            event.current_buffer.text = "?"
            event.current_buffer.validate_and_handle()

        @kb.add("s-tab")
        @kb.add("escape", "m")
        def _cycle_mode(event) -> None:
            order = [ExecutionMode.PLAN, ExecutionMode.ASSISTED, ExecutionMode.AUTONOMOUS]
            next_mode = order[(order.index(self.config.execution_mode) + 1) % len(order)]
            self.config.execution_mode = next_mode
            self._refresh_gateway()
            event.app.invalidate()

        @kb.add("c-t", filter=empty_prompt)
        def _quick_theme(event) -> None:
            event.current_buffer.text = "/theme"
            event.current_buffer.validate_and_handle()

        @kb.add("c-k", filter=empty_prompt)
        def _quick_keys(event) -> None:
            event.current_buffer.text = "/keys"
            event.current_buffer.validate_and_handle()

        @kb.add("c-l")
        def _quick_clear(event) -> None:
            event.current_buffer.text = "/clear"
            event.current_buffer.validate_and_handle()

        session: PromptSession[str] = PromptSession(
            history=FileHistory(str(hist_dir / "repl_history.txt")),
            completer=completer,
            complete_while_typing=True,
            reserve_space_for_menu=0,
            key_bindings=kb,
            style=DynamicStyle(lambda: self.ui.prompt_style),
        )

        task_queue: asyncio.Queue[str] = asyncio.Queue()
        self._task_queue = task_queue
        self._current_run_task = None

        def _refresh_toolbar() -> None:
            try:
                session.app.invalidate()
            except Exception:
                pass

        async def _task_worker() -> None:
            while True:
                prompt_text = await task_queue.get()
                try:
                    self._current_run_task = asyncio.create_task(self.run_prompt(prompt_text))
                    _refresh_toolbar()
                    await self._current_run_task
                except asyncio.CancelledError:
                    pass
                finally:
                    self._current_run_task = None
                    task_queue.task_done()
                    _refresh_toolbar()

        def _term_cols() -> int:
            return max(40, shutil.get_terminal_size((80, 24)).columns - 1)

        def _toolbar() -> HTML:
            cols = _term_cols()
            rule = "─" * cols
            running = self._current_run_task is not None and not self._current_run_task.done()
            queued_n = task_queue.qsize()
            if running:
                status_suffix = f" · running ({queued_n} queued)" if queued_n else " · running"
            else:
                status_suffix = ""
            left_plain = f"? for shortcuts{status_suffix}"
            mode_str = self.config.execution_mode.value.lower()
            right_plain = f"{mode_str} · {self.config.default_provider}/{self.config.default_model} · {self.ui.theme_variant}"
            gap = max(2, cols - len(left_plain) - len(right_plain))
            return HTML(
                f"<bottom-toolbar.line>{rule}</bottom-toolbar.line>\n"
                f"<bottom-toolbar.key>?</bottom-toolbar.key> for shortcuts{status_suffix}"
                f"{' ' * gap}"
                f"<bottom-toolbar.meta>{mode_str} · {self.config.default_provider}/{self.config.default_model} · {self.ui.theme_variant}</bottom-toolbar.meta>"
            )

        worker_task = asyncio.create_task(_task_worker())
        last_sigint_at: float | None = None
        try:
            with patch_stdout(raw=True):
                while True:
                    cols = _term_cols()
                    self.ui.console.print(f"[dim {self.ui.palette['border']}]{'─' * cols}[/]")
                    try:
                        user_text = await session.prompt_async(
                            HTML("<prompt>❯</prompt> "),
                            bottom_toolbar=_toolbar,
                        )
                        last_sigint_at = None
                    except EOFError:
                        self.ui.print_info("\nExiting AZEROX.")
                        break
                    except KeyboardInterrupt:
                        if self._current_run_task is not None and not self._current_run_task.done():
                            self._current_run_task.cancel()
                            continue
                        now = time.monotonic()
                        if last_sigint_at is not None and (now - last_sigint_at) <= 2.0:
                            self.ui.print_info("\nExiting AZEROX.")
                            break
                        last_sigint_at = now
                        self.ui.print_info("Press Ctrl+C again within 2s to exit (or type /exit).")
                        continue

                    stripped = user_text.strip()
                    if not stripped:
                        continue
                    if stripped == "?" or stripped.startswith("/"):
                        should_continue = await self.handle_input(stripped)
                        _refresh_toolbar()
                        if not should_continue:
                            break
                    else:
                        if self._current_run_task is not None and not self._current_run_task.done():
                            pos = task_queue.qsize() + 1
                            preview = stripped[:60] + ("..." if len(stripped) > 60 else "")
                            self.ui.print_info(f"Queued task (#{pos}): {preview}")
                        await task_queue.put(stripped)
                        _refresh_toolbar()
        finally:
            await self.stop_all_tasks()
            self._current_run_task = None
            self._task_queue = None
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass
