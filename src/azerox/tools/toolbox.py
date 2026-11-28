"""Structured tool registry exposed to AZEROX agents."""

from __future__ import annotations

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
from azerox.tools.approvals import ApprovalManager, ApprovalRequest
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
    ) -> None:
        self.workspace = workspace.resolve()
        self.approvals = approvals
        self.patches = patches
        self.scanner = scanner
        self.audit = audit
        self.command_timeout = command_timeout
        self.max_output_bytes = max_output_bytes

    @staticmethod
    def definitions() -> list[ToolDefinition]:
        return [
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
                description="Run a bounded shell command in the workspace.",
                parameters={
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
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
        ]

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
            return ToolResult(ok=res.exit_code == 0 and not res.timed_out, output=combined.strip())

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

        return ToolResult(ok=False, output="", error=f"Unknown tool: {name}")
