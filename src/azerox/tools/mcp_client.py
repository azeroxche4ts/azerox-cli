"""Live MCP (Model Context Protocol) stdio client runtime for Azerox CLI."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
from typing import Any

from azerox.config.models import MCPServerConfig


@dataclass
class MCPToolSpec:
    """Tool discovered from a connected MCP server."""

    server_name: str
    tool_name: str
    qualified_name: str
    description: str
    parameters: dict[str, Any]


class MCPStdioConnection:
    """Manages a single stdio JSON-RPC 2.0 connection to an MCP server."""

    def __init__(self, name: str, cfg: MCPServerConfig) -> None:
        self.name = name
        self.cfg = cfg
        self.process: asyncio.subprocess.Process | None = None
        self._next_id = 1
        self._lock = asyncio.Lock()
        self.tools: list[MCPToolSpec] = []

    async def connect(self, timeout_seconds: float = 10.0) -> list[MCPToolSpec]:
        if not self.cfg.command:
            raise ValueError(f"MCP server '{self.name}' has no command configured")
        env = dict(os.environ)
        env.update(self.cfg.env)
        self.process = await asyncio.create_subprocess_exec(
            self.cfg.command,
            *self.cfg.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        await self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "azerox-cli", "version": "0.1.0"},
            },
            timeout_seconds=timeout_seconds,
        )
        await self._notify("notifications/initialized", {})
        resp = await self._request("tools/list", {}, timeout_seconds=timeout_seconds)
        raw_tools = (resp.get("result") or {}).get("tools") or []
        self.tools = []
        for t in raw_tools:
            tname = str(t.get("name", "")).strip()
            if not tname:
                continue
            qname = f"mcp_{self.name}_{tname}".replace("-", "_")
            self.tools.append(
                MCPToolSpec(
                    server_name=self.name,
                    tool_name=tname,
                    qualified_name=qname,
                    description=f"[MCP:{self.name}] {t.get('description', tname)}",
                    parameters=t.get("inputSchema") or {"type": "object", "properties": {}},
                )
            )
        return self.tools

    async def call_tool(self, tool_name: str, arguments: dict[str, Any], timeout_seconds: float = 30.0) -> str:
        resp = await self._request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
            timeout_seconds=timeout_seconds,
        )
        if "error" in resp:
            err = resp["error"]
            raise RuntimeError(str(err.get("message") if isinstance(err, dict) else err))
        result = resp.get("result") or {}
        content = result.get("content") or []
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(json.dumps(item))
            else:
                parts.append(str(item))
        if result.get("isError"):
            raise RuntimeError("\n".join(parts) or "MCP tool returned error")
        return "\n".join(parts) if parts else json.dumps(result)

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self.process is None or self.process.stdin is None:
            return
        msg = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        self.process.stdin.write(msg.encode("utf-8"))
        await self.process.stdin.drain()

    async def _request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_seconds: float = 15.0,
    ) -> dict[str, Any]:
        if self.process is None or self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError(f"MCP server '{self.name}' is not connected")
        async with self._lock:
            req_id = self._next_id
            self._next_id += 1
            payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n"
            self.process.stdin.write(payload.encode("utf-8"))
            await self.process.stdin.drain()

            async def _read_matching() -> dict[str, Any]:
                assert self.process is not None and self.process.stdout is not None
                while True:
                    line = await self.process.stdout.readline()
                    if not line:
                        raise RuntimeError(f"MCP server '{self.name}' closed stdout")
                    text = line.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    try:
                        obj = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("id") == req_id:
                        return obj

            return await asyncio.wait_for(_read_matching(), timeout=timeout_seconds)

    async def close(self) -> None:
        if self.process is not None:
            if self.process.stdin is not None and not self.process.stdin.is_closing():
                self.process.stdin.close()
            if self.process.returncode is None:
                self.process.terminate()
                try:
                    await asyncio.wait_for(self.process.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    self.process.kill()
                    await self.process.wait()
            transport = getattr(self.process, "_transport", None)
            if transport is not None:
                transport.close()
            self.process = None


class MCPClientManager:
    """Manages active MCP server connections and tool routing."""

    def __init__(self) -> None:
        self.connections: dict[str, MCPStdioConnection] = {}
        self.tools_by_name: dict[str, MCPToolSpec] = {}
        self.errors: dict[str, str] = {}

    async def connect_all(self, servers: dict[str, MCPServerConfig]) -> dict[str, list[MCPToolSpec]]:
        discovered: dict[str, list[MCPToolSpec]] = {}
        for name, cfg in servers.items():
            if not cfg.enabled or not cfg.command:
                continue
            try:
                tools = await self.connect_server(name, cfg)
                discovered[name] = tools
            except Exception as exc:
                self.errors[name] = str(exc)
        return discovered

    async def connect_server(self, name: str, cfg: MCPServerConfig) -> list[MCPToolSpec]:
        if name in self.connections:
            await self.disconnect_server(name)
        conn = MCPStdioConnection(name, cfg)
        tools = await conn.connect()
        self.connections[name] = conn
        self.errors.pop(name, None)
        for spec in tools:
            self.tools_by_name[spec.qualified_name] = spec
        return tools

    async def call_tool(self, qualified_name: str, arguments: dict[str, Any]) -> str:
        spec = self.tools_by_name.get(qualified_name)
        if spec is None:
            raise KeyError(f"Unknown MCP tool: {qualified_name}")
        conn = self.connections.get(spec.server_name)
        if conn is None:
            raise RuntimeError(f"MCP server '{spec.server_name}' is not connected")
        return await conn.call_tool(spec.tool_name, arguments)

    async def disconnect_server(self, name: str) -> None:
        conn = self.connections.pop(name, None)
        if conn is not None:
            await conn.close()
        self.tools_by_name = {k: v for k, v in self.tools_by_name.items() if v.server_name != name}

    async def close_all(self) -> None:
        for name in list(self.connections.keys()):
            await self.disconnect_server(name)
