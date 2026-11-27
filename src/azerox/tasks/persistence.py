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
    ) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO usage_ledger(
                    session_id, task_id, agent_role, provider, model,
                    prompt_tokens, completion_tokens, cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (session_id, task_id, agent_role, provider, model, prompt_tokens, completion_tokens, cost_usd, _now()),
            )
            await db.commit()

    async def get_usage_summary(self, session_id: str | None = None) -> dict[str, Any]:
        async with aiosqlite.connect(self.db_path) as db:
            if session_id:
                cur = await db.execute(
                    "SELECT COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cost_usd), 0.0) "
                    "FROM usage_ledger WHERE session_id = ?;",
                    (session_id,),
                )
            else:
                cur = await db.execute(
                    "SELECT COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cost_usd), 0.0) "
                    "FROM usage_ledger;"
                )
            row = await cur.fetchone()
            pt, ct, cost = int(row[0]), int(row[1]), float(row[2])
            return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct, "cost_usd": round(cost, 6)}

    async def get_usage_by_provider(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """Return token and cost totals grouped by (provider, model)."""
        async with aiosqlite.connect(self.db_path) as db:
            if session_id:
                cur = await db.execute(
                    """
                    SELECT provider, model, COUNT(*),
                           COALESCE(SUM(prompt_tokens), 0),
                           COALESCE(SUM(completion_tokens), 0),
                           COALESCE(SUM(cost_usd), 0.0)
                    FROM usage_ledger
                    WHERE session_id = ?
                    GROUP BY provider, model
                    ORDER BY (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0)) DESC;
                    """,
                    (session_id,),
                )
            else:
                cur = await db.execute(
                    """
                    SELECT provider, model, COUNT(*),
                           COALESCE(SUM(prompt_tokens), 0),
                           COALESCE(SUM(completion_tokens), 0),
                           COALESCE(SUM(cost_usd), 0.0)
                    FROM usage_ledger
                    GROUP BY provider, model
                    ORDER BY (COALESCE(SUM(prompt_tokens), 0) + COALESCE(SUM(completion_tokens), 0)) DESC;
                    """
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
                }
                for r in rows
            ]

    async def reset_usage(self, session_id: str | None = None) -> int:
        """Clear usage ledger rows for a session or globally."""
        async with aiosqlite.connect(self.db_path) as db:
            if session_id:
                cur = await db.execute("DELETE FROM usage_ledger WHERE session_id = ?;", (session_id,))
            else:
                cur = await db.execute("DELETE FROM usage_ledger;")
            await db.commit()
            return cur.rowcount or 0
