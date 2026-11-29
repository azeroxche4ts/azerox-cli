---
name: mcp-server-builder
description: Build custom Model Context Protocol (MCP) servers over stdio/SSE JSON-RPC 2.0 with typed tool schemas and Azerox /mcp integration.
---

# MCP Server Builder

Use this skill when building or debugging Model Context Protocol (MCP) servers or integrating external tools via `/mcp`.

## Guidelines
1. **JSON-RPC 2.0 compliance**: Implement `initialize`, `notifications/initialized`, `tools/list`, and `tools/call` cleanly; keep stdout strictly reserved for JSON-RPC messages (log diagnostics to `stderr`).
2. **Strict tool schemas**: Define clear `name`, `description`, and JSON Schema `inputSchema` for every tool, validating inputs before execution.
3. **Safety & timeouts**: Enforce path/network bounds and bounded timeouts inside tool handlers; return structured `isError: true` responses on failure.
4. **Verify**: Test end-to-end with `MCPClientManager` or `/mcp add <name> <command> [args...]`.
