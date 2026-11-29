"""Structured tool registry exposed to AZEROX agents."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import ipaddress
from pathlib import Path
import re
import shutil
import socket
import sys
from typing import Any
from urllib.parse import quote_plus, urlparse

import httpx

from azerox.config.models import ExecutionMode
from azerox.config.secrets import redact_secrets
from azerox.providers.base import ToolDefinition
from azerox.security.audit import AuditLogger
from azerox.security.permissions import RiskLevel, classify_command_risk
from azerox.security.scanner_sec import SecurityScanner
from azerox.tasks.brain import ArtifactMetadata, ConversationBrain
from azerox.tools.approvals import ApprovalManager, ApprovalRequest
from azerox.tools.background import BackgroundTaskManager, ScheduleManager
from azerox.tools.browser import run_browser_action
from azerox.tools.mcp_client import MCPClientManager
from azerox.tools.shell import run_command_async
from azerox.workspace.patches import PatchManager, WorkspaceBoundaryError, resolve_workspace_path
from azerox.workspace.scanner import WorkspaceScanner


@dataclass
class ToolResult:
    """Structured result returned to an agent after executing a tool."""

    ok: bool
    output: str
    error: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class Toolbox:
    """Executes workspace, search, git, test, and shell tools under approval/audit gates."""

    def __init__(
        self,
        workspace: Path,
        approvals: ApprovalManager,
        patches: PatchManager,
        scanner: WorkspaceScanner,
        audit: AuditLogger | None = None,
        command_timeout: int = 120,
        max_output_bytes: int = 65536,
        brain: ConversationBrain | None = None,
        background_tasks: BackgroundTaskManager | None = None,
        scheduler: ScheduleManager | None = None,
        mcp_manager: MCPClientManager | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.approvals = approvals
        self.patches = patches
        self.scanner = scanner
        self.audit = audit
        self.command_timeout = command_timeout
        self.max_output_bytes = max_output_bytes
        self.brain = brain
        self.background_tasks = background_tasks or BackgroundTaskManager()
        self.scheduler = scheduler or ScheduleManager()
        self.mcp_manager = mcp_manager or MCPClientManager()
        self.subagent_invoker: Callable[[str, str], Awaitable[tuple[str, str]]] | None = None
        self.message_router: Callable[[str, str], Awaitable[str]] | None = None
        self.question_handler: Callable[[str, list[str]], Awaitable[str]] | None = None
        self.schedule_wakeup: Callable[[str], Awaitable[None] | None] | None = None
        self.turn_artifacts: list[tuple[Path, ArtifactMetadata]] = []

    def definitions(self) -> list[ToolDefinition]:
        base = [
            ToolDefinition(
                name="list_files",
                description="List non-ignored files in the workspace.",
                parameters={"type": "object", "properties": {"limit": {"type": "integer"}}},
            ),
            ToolDefinition(
                name="read_file",
                description="Read a file inside the workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="search_code",
                description="Search text or Python symbols across the workspace.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "symbols_only": {"type": "boolean"}},
                    "required": ["query"],
                },
            ),
            ToolDefinition(
                name="write_file",
                description="Create or overwrite a file in the workspace.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            ),
            ToolDefinition(
                name="edit_file",
                description="Replace an exact target block in an existing workspace file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "target": {"type": "string"},
                        "replacement": {"type": "string"},
                    },
                    "required": ["path", "target", "replacement"],
                },
            ),
            ToolDefinition(
                name="run_command",
                description="Run a bounded shell command in the workspace (set background=true or is_daemon=true for long-running tasks).",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "background": {"type": "boolean"},
                        "is_daemon": {"type": "boolean"},
                        "wait_ms": {"type": "integer"},
                    },
                    "required": ["command"],
                },
            ),
            ToolDefinition(
                name="git_status",
                description="Inspect git status and diff summary.",
                parameters={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="git_log",
                description="Show recent git commit history.",
                parameters={"type": "object", "properties": {"limit": {"type": "integer"}}},
            ),
            ToolDefinition(
                name="git_commit",
                description="Stage all changes and create a git commit (requires approval).",
                parameters={
                    "type": "object",
                    "properties": {"message": {"type": "string"}},
                    "required": ["message"],
                },
            ),
            ToolDefinition(
                name="run_linter",
                description="Run code linter or syntax check across the workspace.",
                parameters={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="project_summary",
                description="Summarize workspace languages, frameworks, and key files.",
                parameters={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="security_scan",
                description="Run defensive static code and secret scan on the workspace.",
                parameters={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="fetch_url",
                description="Fetch read-only HTTP(S) documentation or API text.",
                parameters={
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                    "required": ["url"],
                },
            ),
            ToolDefinition(
                name="web_search",
                description="Search the web for documentation, CVEs, or technical references.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            ),
            ToolDefinition(
                name="write_artifact",
                description="Write a structured markdown artifact into brain/<session_id>/ with metadata.",
                parameters={
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string"},
                        "content": {"type": "string"},
                        "summary": {"type": "string"},
                        "user_facing": {"type": "boolean"},
                        "request_feedback": {"type": "boolean"},
                    },
                    "required": ["filename", "content", "summary"],
                },
            ),
            ToolDefinition(
                name="read_artifact",
                description="Read a markdown artifact from brain/<session_id>/.",
                parameters={
                    "type": "object",
                    "properties": {"filename": {"type": "string"}},
                    "required": ["filename"],
                },
            ),
            ToolDefinition(
                name="scratch_write",
                description="Write a temporary script or intermediate file into brain/<session_id>/scratch/.",
                parameters={
                    "type": "object",
                    "properties": {"filename": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["filename", "content"],
                },
            ),
            ToolDefinition(
                name="scratch_read",
                description="Read a file from brain/<session_id>/scratch/.",
                parameters={
                    "type": "object",
                    "properties": {"filename": {"type": "string"}},
                    "required": ["filename"],
                },
            ),
            ToolDefinition(
                name="invoke_subagent",
                description="Launch a specialized subagent (e.g. researcher, engineer, tester, reviewer) for a focused subtask.",
                parameters={
                    "type": "object",
                    "properties": {
                        "role": {"type": "string"},
                        "prompt": {"type": "string"},
                    },
                    "required": ["role", "prompt"],
                },
            ),
            ToolDefinition(
                name="send_message",
                description="Send a message to an active subagent by ID and record it in brain/messages.",
                parameters={
                    "type": "object",
                    "properties": {
                        "recipient": {"type": "string"},
                        "message": {"type": "string"},
                    },
                    "required": ["recipient", "message"],
                },
            ),
            ToolDefinition(
                name="manage_task",
                description="Manage background shell tasks and schedules (list, status, send_input, kill).",
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "status", "send_input", "kill"]},
                        "task_id": {"type": "string"},
                        "input": {"type": "string"},
                    },
                    "required": ["action"],
                },
            ),
            ToolDefinition(
                name="schedule",
                description="Schedule a one-shot timer (duration_seconds) or recurring interval (interval_seconds).",
                parameters={
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "duration_seconds": {"type": "number"},
                        "interval_seconds": {"type": "number"},
                        "max_iterations": {"type": "integer"},
                    },
                    "required": ["prompt"],
                },
            ),
            ToolDefinition(
                name="ask_question",
                description="Ask the user a structured multiple-choice question when clarification is needed.",
                parameters={
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "options": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["question", "options"],
                },
            ),
            ToolDefinition(
                name="browser_action",
                description="Run a headless Playwright browser action (open, text, click, fill, screenshot).",
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["open", "text", "click", "fill", "screenshot"]},
                        "url": {"type": "string"},
                        "selector": {"type": "string"},
                        "text": {"type": "string"},
                        "screenshot_name": {"type": "string"},
                    },
                    "required": ["action", "url"],
                },
            ),
        ]
        if self.mcp_manager and self.mcp_manager.tools_by_name:
            for spec in self.mcp_manager.tools_by_name.values():
                base.append(
                    ToolDefinition(
                        name=spec.qualified_name,
                        description=spec.description,
                        parameters=spec.parameters,
                    )
                )
        return base

    async def execute(self, name: str, args: dict[str, Any], agent_name: str = "system") -> ToolResult:
        try:
            res = await self._dispatch(name, args, agent_name=agent_name)
        except WorkspaceBoundaryError as exc:
            res = ToolResult(ok=False, output="", error=str(exc))
        except Exception as exc:
            res = ToolResult(ok=False, output="", error=f"{type(exc).__name__}: {exc}")

        if self.audit is not None:
            self.audit.log(
                "tool_call",
                {"agent": agent_name, "tool": name, "ok": res.ok, "error": res.error[:200]},
            )
        return res

    async def _dispatch(self, name: str, args: dict[str, Any], agent_name: str = "system") -> ToolResult:
        allow_outside = self.approvals.mode == ExecutionMode.AUTONOMOUS

        if name == "list_files":
            limit = int(args.get("limit", 100))
            files = [str(p.relative_to(self.workspace)) for p in self.scanner.list_files(max_files=limit)]
            return ToolResult(ok=True, output="\n".join(files), data={"count": len(files)})

        if name == "read_file":
            target = resolve_workspace_path(self.workspace, args["path"], allow_outside=allow_outside)
            if not target.is_file():
                return ToolResult(ok=False, output="", error=f"File not found: {args['path']}")
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, int(args.get("start_line", 1)))
            end = min(len(lines), int(args.get("end_line", start + 250)))
            snippet = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
            return ToolResult(ok=True, output=snippet, data={"total_lines": len(lines)})

        if name == "search_code":
            query = str(args["query"])
            matches = (
                self.scanner.search_symbols(query)
                if args.get("symbols_only")
                else self.scanner.search_text(query)
            )
            rendered = "\n".join(f"{m.path}:{m.line}: {m.preview}" for m in matches) or "No matches."
            return ToolResult(ok=True, output=rendered, data={"matches": len(matches)})

        if name == "write_file":
            rel_path = str(args["path"])
            ok, reason = self.approvals.check(
                ApprovalRequest(action="write_file", target=rel_path, risk=RiskLevel.MEDIUM, details="Write file")
            )
            if not ok:
                return ToolResult(ok=False, output="", error=reason)
            change = self.patches.write_file(
                rel_path, str(args["content"]), owner=agent_name, allow_outside=allow_outside
            )
            return ToolResult(ok=True, output=f"Wrote {change.rel_path}", data={"diff": change.diff})

        if name == "edit_file":
            rel_path = str(args["path"])
            ok, reason = self.approvals.check(
                ApprovalRequest(action="edit_file", target=rel_path, risk=RiskLevel.MEDIUM, details="Edit file")
            )
            if not ok:
                return ToolResult(ok=False, output="", error=reason)
            change = self.patches.edit_file(
                rel_path,
                str(args["target"]),
                str(args["replacement"]),
                owner=agent_name,
                allow_outside=allow_outside,
            )
            return ToolResult(ok=True, output=f"Edited {change.rel_path}", data={"diff": change.diff})

        if name == "run_command":
            cmd = str(args["command"])
            risk, reason = classify_command_risk(cmd)
            ok, gate_msg = self.approvals.check(
                ApprovalRequest(action="run_command", target=cmd, risk=risk, details=reason)
            )
            if not ok:
                return ToolResult(ok=False, output="", error=gate_msg)
            is_daemon = bool(args.get("is_daemon", False))
            want_bg = bool(args.get("background", False)) or is_daemon or ("wait_ms" in args)
            if want_bg:
                wait_ms = int(args.get("wait_ms", 500 if is_daemon else 5000))
                log_dir = self.brain.tasks_dir if self.brain is not None else None
                bt, completed = await self.background_tasks.start_command(
                    cmd,
                    self.workspace,
                    wait_ms=wait_ms,
                    is_daemon=is_daemon,
                    log_dir=log_dir,
                )
                if completed:
                    out_txt = f"exit={bt.exit_code}\n{bt.output_text()}".strip()
                    return ToolResult(
                        ok=bt.exit_code == 0,
                        output=out_txt,
                        error="" if bt.exit_code == 0 else out_txt,
                        data={"task_id": bt.task_id, "status": bt.status},
                    )
                return ToolResult(
                    ok=True,
                    output=f"Started background task {bt.task_id} (status={bt.status}, log={bt.log_path or 'memory'})",
                    data={"task_id": bt.task_id, "status": bt.status},
                )
            use_shell = any(op in cmd for op in ("|", "&&", "||", ";", ">", "<"))
            res = await run_command_async(
                cmd,
                self.workspace,
                timeout_seconds=self.command_timeout,
                max_output_bytes=self.max_output_bytes,
                use_shell=use_shell,
            )
            combined = f"exit={res.exit_code} ({res.duration_ms}ms)\n{res.stdout}"
            if res.stderr:
                combined += f"\n[stderr]\n{res.stderr}"
            ok_cmd = res.exit_code == 0 and not res.timed_out
            return ToolResult(
                ok=ok_cmd,
                output=combined.strip(),
                error="" if ok_cmd else (res.stderr.strip() or combined.strip()),
            )

        if name == "git_status":
            res = await run_command_async(["git", "status", "--short"], self.workspace, timeout_seconds=15)
            diff_res = await run_command_async(["git", "diff", "--stat"], self.workspace, timeout_seconds=15)
            out = (res.stdout or "Clean working tree.") + ("\n" + diff_res.stdout if diff_res.stdout else "")
            return ToolResult(ok=res.exit_code == 0, output=out.strip(), error=res.stderr)

        if name == "git_log":
            limit = max(1, min(int(args.get("limit", 10)), 50))
            res = await run_command_async(["git", "log", f"-n{limit}", "--oneline"], self.workspace, timeout_seconds=15)
            return ToolResult(ok=res.exit_code == 0, output=res.stdout.strip() or "No commits.", error=res.stderr)

        if name == "git_commit":
            msg = str(args["message"]).strip()
            ok, reason = self.approvals.check(
                ApprovalRequest(action="git_commit", target=msg, risk=RiskLevel.HIGH, details="Stage and commit changes")
            )
            if not ok:
                return ToolResult(ok=False, output="", error=reason)
            add_res = await run_command_async(["git", "add", "-A"], self.workspace, timeout_seconds=15)
            if add_res.exit_code != 0:
                return ToolResult(ok=False, output="", error=add_res.stderr)
            commit_res = await run_command_async(["git", "commit", "-m", msg], self.workspace, timeout_seconds=15)
            return ToolResult(ok=commit_res.exit_code == 0, output=commit_res.stdout.strip(), error=commit_res.stderr)

        if name == "run_linter":
            if shutil.which("ruff"):
                res = await run_command_async(["ruff", "check", "."], self.workspace, timeout_seconds=60)
                return ToolResult(ok=res.exit_code == 0, output=res.stdout or "Ruff: no issues.", error=res.stderr)
            py_files = [str(p.relative_to(self.workspace)) for p in self.scanner.list_files(max_files=300) if p.suffix == ".py"]
            if not py_files:
                return ToolResult(ok=True, output="No Python files to lint.")
            res = await run_command_async([sys.executable, "-m", "py_compile", *py_files[:100]], self.workspace, timeout_seconds=30)
            return ToolResult(ok=res.exit_code == 0, output=res.stdout or f"Syntax check passed ({len(py_files[:100])} files).", error=res.stderr)

        if name == "project_summary":
            s = self.scanner.summarize()
            text = (
                f"Root: {s.root}\nGit: {s.is_git_repo}\nFiles: {s.file_count}\n"
                f"Languages: {', '.join(s.languages) or 'none'}\n"
                f"Frameworks: {', '.join(s.frameworks) or 'none'}\n"
                f"Key files: {', '.join(s.key_files) or 'none'}"
            )
            return ToolResult(ok=True, output=text)

        if name == "security_scan":
            report = SecurityScanner(self.workspace).scan()
            counts = report.counts_by_severity()
            lines = [f"Scanned {report.files_scanned} files: {counts}"]
            for f in report.findings[:20]:
                lines.append(f"[{f.severity}] {f.file}:{f.line} - {f.title}")
            return ToolResult(ok=True, output="\n".join(lines), data=counts)

        if name == "fetch_url":
            url = str(args["url"]).strip()
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                return ToolResult(ok=False, output="", error="Only valid http:// and https:// URLs are supported.")
            host = parsed.hostname.lower()
            if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
                return ToolResult(ok=False, output="", error=f"Blocked local/internal host: {host}")
            try:
                for info in socket.getaddrinfo(host, None):
                    ip = ipaddress.ip_address(info[4][0])
                    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                        return ToolResult(ok=False, output="", error=f"Blocked non-public IP for {host}: {ip}")
            except socket.gaierror:
                pass
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as client:
                resp = await client.get(url)
                body = redact_secrets(resp.text[:16384])
                return ToolResult(ok=resp.status_code < 400, output=f"HTTP {resp.status_code}\n{body}")

        if name == "web_search":
            query = str(args["query"]).strip()
            limit = max(1, min(int(args.get("limit", 5)), 10))
            if not query:
                return ToolResult(ok=False, output="", error="Query cannot be empty.")
            search_url = f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1"
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(search_url)
                data = resp.json() if resp.status_code == 200 else {}
            results: list[str] = []
            if data.get("AbstractText"):
                results.append(f"- {data.get('Heading', query)}: {data['AbstractText']} ({data.get('AbstractURL', '')})")
            for topic in data.get("RelatedTopics", []):
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append(f"- {topic['Text']} ({topic.get('FirstURL', '')})")
                if len(results) >= limit:
                    break
            if not results:
                return ToolResult(ok=True, output=f"No instant results for '{query}'.")
            return ToolResult(ok=True, output="\n".join(results[:limit]))

        if name == "write_artifact":
            if self.brain is None:
                return ToolResult(ok=False, output="", error="Conversation brain is not initialized.")
            meta = ArtifactMetadata(
                summary=str(args.get("summary", "")).strip() or "Artifact",
                user_facing=bool(args.get("user_facing", True)),
                request_feedback=bool(args.get("request_feedback", False)),
            )
            path = self.brain.write_artifact(str(args["filename"]), str(args["content"]), metadata=meta)
            self.turn_artifacts.append((path, meta))
            return ToolResult(
                ok=True,
                output=f"Wrote artifact {path}",
                data={"path": str(path), "user_facing": meta.user_facing, "request_feedback": meta.request_feedback},
            )

        if name == "read_artifact":
            if self.brain is None:
                return ToolResult(ok=False, output="", error="Conversation brain is not initialized.")
            fname = str(args["filename"]).strip()
            if not fname.endswith(".md"):
                fname = f"{fname}.md"
            target = self.brain.root / Path(fname).name
            if not target.is_file():
                return ToolResult(ok=False, output="", error=f"Artifact not found: {fname}")
            return ToolResult(ok=True, output=target.read_text(encoding="utf-8", errors="replace"))

        if name == "scratch_write":
            if self.brain is None:
                return ToolResult(ok=False, output="", error="Conversation brain is not initialized.")
            target = self.brain.scratch_path(str(args["filename"]))
            target.write_text(str(args["content"]), encoding="utf-8")
            return ToolResult(ok=True, output=f"Wrote scratch file {target}", data={"path": str(target)})

        if name == "scratch_read":
            if self.brain is None:
                return ToolResult(ok=False, output="", error="Conversation brain is not initialized.")
            target = self.brain.scratch_path(str(args["filename"]))
            if not target.is_file():
                return ToolResult(ok=False, output="", error=f"Scratch file not found: {target.name}")
            return ToolResult(ok=True, output=target.read_text(encoding="utf-8", errors="replace"))

        if name == "invoke_subagent":
            if self.subagent_invoker is None:
                return ToolResult(ok=False, output="", error="Subagent invoker is not wired.")
            role_name = str(args["role"]).strip().lower()
            prompt_txt = str(args["prompt"]).strip()
            sub_id, output = await self.subagent_invoker(role_name, prompt_txt)
            if self.brain is not None:
                self.brain.record_message(agent_name, sub_id, prompt_txt)
                self.brain.record_message(sub_id, agent_name, output[:500])
            return ToolResult(ok=True, output=f"[subagent {sub_id} ({role_name})]\n{output}", data={"subagent_id": sub_id})

        if name == "send_message":
            recipient = str(args["recipient"]).strip()
            msg = str(args["message"]).strip()
            if self.brain is not None:
                self.brain.record_message(agent_name, recipient, msg)
            if self.message_router is not None:
                reply = await self.message_router(recipient, msg)
                return ToolResult(ok=True, output=reply)
            return ToolResult(ok=True, output=f"Message recorded for {recipient}.")

        if name == "manage_task":
            act = str(args["action"]).strip().lower()
            tid = str(args.get("task_id", "")).strip()
            if act == "list":
                tasks = self.background_tasks.list_tasks()
                jobs = self.scheduler.list_jobs()
                lines = [f"{t['task_id']}: {t['status']} ({t['command']})" for t in tasks]
                lines.extend(f"{j['job_id']}: {j['status']} (every {j['interval_seconds']}s)" for j in jobs)
                return ToolResult(ok=True, output="\n".join(lines) or "No active background tasks or schedules.")
            if act == "status":
                bt = self.background_tasks.get_task(tid)
                if bt is None:
                    return ToolResult(ok=False, output="", error=f"Unknown task_id: {tid}")
                return ToolResult(
                    ok=True,
                    output=f"status={bt.status} exit={bt.exit_code}\n{bt.output_text()}".strip(),
                    data={"status": bt.status, "exit_code": bt.exit_code},
                )
            if act == "send_input":
                ok_send = await self.background_tasks.send_input(tid, str(args.get("input", "")))
                return ToolResult(ok=ok_send, output="Input delivered." if ok_send else "", error="" if ok_send else f"Cannot send input to {tid}")
            if act == "kill":
                if tid.startswith("sched-"):
                    ok_kill = await self.scheduler.cancel_job(tid)
                else:
                    ok_kill = await self.background_tasks.kill_task(tid)
                return ToolResult(ok=ok_kill, output=f"Cancelled {tid}." if ok_kill else "", error="" if ok_kill else f"Unknown task_id: {tid}")
            return ToolResult(ok=False, output="", error=f"Unsupported manage_task action: {act}")

        if name == "schedule":
            prompt_txt = str(args["prompt"]).strip()
            if "interval_seconds" in args and args["interval_seconds"] is not None:
                max_it = int(args["max_iterations"]) if args.get("max_iterations") is not None else None
                job = self.scheduler.schedule_recurring(
                    float(args["interval_seconds"]),
                    prompt_txt,
                    max_iterations=max_it,
                    on_fire=self.schedule_wakeup,
                )
                return ToolResult(ok=True, output=f"Scheduled recurring job {job.job_id} every {job.interval_seconds}s", data={"job_id": job.job_id})
            dur = float(args.get("duration_seconds", 5.0))
            job = self.scheduler.schedule_timer(dur, prompt_txt, on_fire=self.schedule_wakeup)
            return ToolResult(ok=True, output=f"Scheduled one-shot timer {job.job_id} for {job.interval_seconds}s", data={"job_id": job.job_id})

        if name == "ask_question":
            question = str(args["question"]).strip()
            options = [str(o) for o in (args.get("options") or []) if str(o).strip()]
            if not options:
                return ToolResult(ok=False, output="", error="At least one option is required.")
            if self.question_handler is not None:
                choice = await self.question_handler(question, options)
                return ToolResult(ok=True, output=f"User selected: {choice}", data={"choice": choice})
            return ToolResult(ok=True, output=f"Non-interactive mode: defaulted to '{options[0]}'", data={"choice": options[0]})

        if name == "browser_action":
            act = str(args["action"]).strip()
            url = str(args["url"]).strip()
            shot_path = None
            if act == "screenshot":
                shot_name = str(args.get("screenshot_name") or "browser_screenshot.png")
                shot_path = self.brain.scratch_path(shot_name) if self.brain is not None else (self.workspace / shot_name)
            ok_b, msg_b = await run_browser_action(
                act,
                url=url,
                selector=str(args.get("selector", "")),
                text=str(args.get("text", "")),
                screenshot_path=shot_path,
            )
            return ToolResult(ok=ok_b, output=msg_b if ok_b else "", error="" if ok_b else msg_b)

        if self.mcp_manager and name in self.mcp_manager.tools_by_name:
            out = await self.mcp_manager.call_tool(name, args)
            return ToolResult(ok=True, output=out)

        return ToolResult(ok=False, output="", error=f"Unknown tool: {name}")
