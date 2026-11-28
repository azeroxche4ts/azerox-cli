"""SQLite persistence with schema migrations, checkpoints, and usage ledger."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from azerox.config.models import default_data_dir
from azerox.config.secrets import redact_secrets

SCHEMA_VERSION = 1

_MIGRATIONS: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS schema_version (
        version INTEGER PRIMARY KEY
    );
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        workspace TEXT NOT NULL,
        mode TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS tasks (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        title TEXT NOT NULL,
        goal TEXT NOT NULL,
        status TEXT NOT NULL,
        priority INTEGER NOT NULL DEFAULT 1,
        report TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY(session_id) REFERENCES sessions(id)
    );
    CREATE TABLE IF NOT EXISTS subtasks (
        id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        role TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        dependencies_json TEXT NOT NULL DEFAULT '[]',
        owned_paths_json TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL,
        result TEXT NOT NULL DEFAULT '',
        error TEXT NOT NULL DEFAULT '',
        retries INTEGER NOT NULL DEFAULT 0,
        provider TEXT NOT NULL DEFAULT '',
        model TEXT NOT NULL DEFAULT '',
        FOREIGN KEY(task_id) REFERENCES tasks(id)
    );
    CREATE TABLE IF NOT EXISTS agent_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        task_id TEXT NOT NULL,
        sender TEXT NOT NULL,
        recipient TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS usage_ledger (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        agent_role TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_tokens INTEGER NOT NULL,
        completion_tokens INTEGER NOT NULL,
        cost_usd REAL NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StateStore:
    """Async SQLite persistence store for AZEROX sessions, tasks, and cost tracking."""

    def __init__(self, db_path: Path | None = None) -> None:
        base = default_data_dir()
        self.db_path = db_path or (base / "azerox.db")

    async def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA journal_mode=WAL;")
            await db.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY);")
            cur = await db.execute("SELECT MAX(version) FROM schema_version;")
            row = await cur.fetchone()
            current = int(row[0]) if row and row[0] is not None else 0
            for idx in range(current, len(_MIGRATIONS)):
                await db.executescript(_MIGRATIONS[idx])
                await db.execute("INSERT OR REPLACE INTO schema_version(version) VALUES (?);", (idx + 1,))
            cur_cols = await db.execute("PRAGMA table_info(usage_ledger);")
            existing_cols = {str(r[1]) for r in await cur_cols.fetchall()}
            extra_cols = {
                "cached_tokens": "INTEGER NOT NULL DEFAULT 0",
                "reasoning_tokens": "INTEGER NOT NULL DEFAULT 0",
                "latency_ms": "REAL NOT NULL DEFAULT 0.0",
                "status": "TEXT NOT NULL DEFAULT 'ok'",
                "category": "TEXT NOT NULL DEFAULT 'general'",
                "is_estimated": "INTEGER NOT NULL DEFAULT 0",
            }
            for col_name, col_def in extra_cols.items():
                if col_name not in existing_cols:
                    await db.execute(f"ALTER TABLE usage_ledger ADD COLUMN {col_name} {col_def};")
            await db.commit()

    async def create_session(self, workspace: str, mode: str, provider: str, model: str) -> str:
        sid = uuid.uuid4().hex[:12]
        now = _now()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO sessions(id, workspace, mode, provider, model, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'active', ?, ?);",
                (sid, workspace, mode, provider, model, now, now),
            )
            await db.commit()
        return sid

    async def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?;",
                (limit,),
            )
            rows = await cur.fetchall()
            return [dict(r) for r in rows]

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM sessions WHERE id = ?;", (session_id,))
            row = await cur.fetchone()
            return dict(row) if row else None

    async def create_task(self, session_id: str, title: str, goal: str, priority: int = 1) -> str:
        tid = uuid.uuid4().hex[:12]
        now = _now()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO tasks(id, session_id, title, goal, status, priority, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?, ?, ?);",
                (tid, session_id, redact_secrets(title), redact_secrets(goal), priority, now, now),
            )
            await db.commit()
        return tid

    async def update_task(self, task_id: str, status: str, report: str = "") -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE tasks SET status = ?, report = ?, updated_at = ? WHERE id = ?;",
                (status, redact_secrets(report), _now(), task_id),
            )
            await db.commit()

    async def list_tasks(self, session_id: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            if session_id:
                cur = await db.execute(
                    "SELECT * FROM tasks WHERE session_id = ? ORDER BY created_at DESC LIMIT ?;",
                    (session_id, limit),
                )
            else:
                cur = await db.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?;", (limit,))
            return [dict(r) for r in await cur.fetchall()]

    async def upsert_subtask(
        self,
        subtask_id: str,
        task_id: str,
        role: str,
        title: str,
        description: str,
        dependencies: list[str],
        owned_paths: list[str],
        status: str,
        result: str = "",
        error: str = "",
        retries: int = 0,
        provider: str = "",
        model: str = "",
    ) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO subtasks(
                    id, task_id, role, title, description, dependencies_json, owned_paths_json,
                    status, result, error, retries, provider, model
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status=excluded.status,
                    result=excluded.result,
                    error=excluded.error,
                    retries=excluded.retries,
                    provider=excluded.provider,
                    model=excluded.model;
                """,
                (
                    subtask_id,
                    task_id,
                    role,
                    redact_secrets(title),
                    redact_secrets(description),
                    json.dumps(dependencies),
                    json.dumps(owned_paths),
                    status,
                    redact_secrets(result),
                    redact_secrets(error),
                    retries,
                    provider,
                    model,
                ),
            )
            await db.commit()

    async def record_message(self, task_id: str, sender: str, recipient: str, content: str) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO agent_messages(task_id, sender, recipient, content, created_at) VALUES (?, ?, ?, ?, ?);",
                (task_id, sender, recipient, redact_secrets(content), _now()),
            )
            await db.commit()

    async def record_usage(
        self,
        session_id: str,
        task_id: str,
        agent_role: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        *,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        latency_ms: float = 0.0,
        status: str = "ok",
        category: str = "general",
        is_estimated: bool = False,
    ) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO usage_ledger(
                    session_id, task_id, agent_role, provider, model,
                    prompt_tokens, completion_tokens, cost_usd, created_at,
                    cached_tokens, reasoning_tokens, latency_ms, status, category, is_estimated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    session_id,
                    task_id,
                    agent_role,
                    provider,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    _now(),
                    cached_tokens,
                    reasoning_tokens,
                    round(float(latency_ms), 1),
                    status,
                    category,
                    1 if is_estimated else 0,
                ),
            )
            await db.commit()

    @staticmethod
    def _usage_where(session_id: str | None = None, since_iso: str | None = None) -> tuple[str, tuple[Any, ...]]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if since_iso:
            clauses.append("created_at >= ?")
            params.append(since_iso)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", tuple(params)

    async def get_usage_summary(self, session_id: str | None = None, since_iso: str | None = None) -> dict[str, Any]:
        where, params = self._usage_where(session_id=session_id, since_iso=since_iso)
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                f"""
                SELECT COUNT(*),
                       COALESCE(SUM(prompt_tokens), 0),
                       COALESCE(SUM(completion_tokens), 0),
                       COALESCE(SUM(cost_usd), 0.0),
                       COALESCE(SUM(cached_tokens), 0),
                       COALESCE(SUM(reasoning_tokens), 0),
                       COALESCE(SUM(CASE WHEN LOWER(provider) = 'ollama' THEN 1 ELSE 0 END), 0),
                       COALESCE(AVG(latency_ms), 0.0)
                FROM usage_ledger{where};
                """,
                params,
            )
            row = await cur.fetchone()
            calls = int(row[0])
            pt, ct, cost = int(row[1]), int(row[2]), float(row[3])
            cached, reasoning = int(row[4]), int(row[5])
            local_calls = int(row[6])
            avg_lat = float(row[7])
            return {
                "calls": calls,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "cached_tokens": cached,
                "reasoning_tokens": reasoning,
                "cost_usd": round(cost, 6),
                "local_calls": local_calls,
                "local_pct": round((local_calls / calls) * 100.0, 1) if calls else 0.0,
                "avg_latency_ms": round(avg_lat, 1),
            }

    async def get_usage_by_provider(
        self, session_id: str | None = None, since_iso: str | None = None
    ) -> list[dict[str, Any]]:
        """Return token and cost totals grouped by (provider, model)."""
        where, params = self._usage_where(session_id=session_id, since_iso=since_iso)
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                f"""
                SELECT provider, model, COUNT(*),
                       COALESCE(SUM(prompt_tokens), 0),
                       COALESCE(SUM(completion_tokens), 0),
                       COALESCE(SUM(cost_usd), 0.0),
                       COALESCE(AVG(latency_ms), 0.0)
                FROM usage_ledger{where}
                GROUP BY provider, model
                ORDER BY (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0)) DESC;
                """,
                params,
            )
            rows = await cur.fetchall()
            return [
                {
                    "provider": str(r[0]),
                    "model": str(r[1]),
                    "calls": int(r[2]),
                    "prompt_tokens": int(r[3]),
                    "completion_tokens": int(r[4]),
                    "total_tokens": int(r[3]) + int(r[4]),
                    "cost_usd": round(float(r[5]), 6),
                    "avg_latency_ms": round(float(r[6]), 1),
                }
                for r in rows
            ]

    async def get_usage_by_agent(
        self, session_id: str | None = None, since_iso: str | None = None
    ) -> list[dict[str, Any]]:
        """Return token and cost totals grouped by agent_role."""
        where, params = self._usage_where(session_id=session_id, since_iso=since_iso)
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                f"""
                SELECT agent_role, COUNT(*),
                       COALESCE(SUM(prompt_tokens), 0),
                       COALESCE(SUM(completion_tokens), 0),
                       COALESCE(SUM(cost_usd), 0.0)
                FROM usage_ledger{where}
                GROUP BY agent_role
                ORDER BY (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0)) DESC;
                """,
                params,
            )
            return [
                {
                    "agent_role": str(r[0]),
                    "calls": int(r[1]),
                    "prompt_tokens": int(r[2]),
                    "completion_tokens": int(r[3]),
                    "total_tokens": int(r[2]) + int(r[3]),
                    "cost_usd": round(float(r[4]), 6),
                }
                for r in await cur.fetchall()
            ]

    async def get_usage_by_category(
        self, session_id: str | None = None, since_iso: str | None = None
    ) -> list[dict[str, Any]]:
        """Return token and cost totals grouped by task category."""
        where, params = self._usage_where(session_id=session_id, since_iso=since_iso)
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                f"""
                SELECT category, COUNT(*),
                       COALESCE(SUM(prompt_tokens), 0),
                       COALESCE(SUM(completion_tokens), 0),
                       COALESCE(SUM(cost_usd), 0.0)
                FROM usage_ledger{where}
                GROUP BY category
                ORDER BY (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0)) DESC;
                """,
                params,
            )
            return [
                {
                    "category": str(r[0]),
                    "calls": int(r[1]),
                    "prompt_tokens": int(r[2]),
                    "completion_tokens": int(r[3]),
                    "total_tokens": int(r[2]) + int(r[3]),
                    "cost_usd": round(float(r[4]), 6),
                }
                for r in await cur.fetchall()
            ]

    async def list_usage_history(
        self, limit: int = 25, session_id: str | None = None, since_iso: str | None = None
    ) -> list[dict[str, Any]]:
        """Return recent request usage records."""
        where, params = self._usage_where(session_id=session_id, since_iso=since_iso)
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                f"SELECT * FROM usage_ledger{where} ORDER BY id DESC LIMIT ?;",
                (*params, limit),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def reset_usage(self, session_id: str | None = None) -> int:
        """Clear usage ledger rows for a session or globally."""
        async with aiosqlite.connect(self.db_path) as db:
            if session_id:
                cur = await db.execute("DELETE FROM usage_ledger WHERE session_id = ?;", (session_id,))
            else:
                cur = await db.execute("DELETE FROM usage_ledger;")
            await db.commit()
            return cur.rowcount or 0
