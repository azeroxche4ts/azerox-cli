"""Background process task manager and timer/schedule manager for Azerox CLI."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import uuid


@dataclass
class BackgroundTask:
    """Tracks a running or finished background shell process."""

    task_id: str
    command: str
    cwd: Path
    is_daemon: bool = False
    status: str = "running"  # running | done | failed | killed
    exit_code: int | None = None
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: str | None = None
    log_path: Path | None = None
    output_chunks: list[str] = field(default_factory=list)
    process: asyncio.subprocess.Process | None = None
    reader_task: asyncio.Task[None] | None = None

    def output_text(self, tail_chars: int = 8000) -> str:
        text = "".join(self.output_chunks)
        if len(text) > tail_chars:
            return "... [truncated]\n" + text[-tail_chars:]
        return text


class BackgroundTaskManager:
    """Manages async shell tasks (foreground-with-timeout or daemon) and their logs."""

    def __init__(self, max_buffer_chars: int = 65536) -> None:
        self.max_buffer_chars = max_buffer_chars
        self.tasks: dict[str, BackgroundTask] = {}

    async def start_command(
        self,
        command: str,
        cwd: Path,
        *,
        wait_ms: int = 5000,
        is_daemon: bool = False,
        log_dir: Path | None = None,
    ) -> tuple[BackgroundTask, bool]:
        """Start a shell command; returns (task, completed_synchronously)."""
        tid = f"bg-{uuid.uuid4().hex[:8]}"
        log_path = (log_dir / f"task-{tid}.log") if log_dir is not None else None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)

        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(cwd),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        bt = BackgroundTask(
            task_id=tid,
            command=command,
            cwd=cwd,
            is_daemon=is_daemon,
            log_path=log_path,
            process=proc,
        )
        self.tasks[tid] = bt

        async def _reader() -> None:
            total = 0
            try:
                assert proc.stdout is not None
                while True:
                    chunk = await proc.stdout.read(4096)
                    if not chunk:
                        break
                    text = chunk.decode("utf-8", errors="replace")
                    if log_path is not None:
                        with log_path.open("a", encoding="utf-8") as fh:
                            fh.write(text)
                    if total < self.max_buffer_chars:
                        bt.output_chunks.append(text[: self.max_buffer_chars - total])
                        total += len(text)
                rc = await proc.wait()
                bt.exit_code = rc
                if bt.status == "running":
                    bt.status = "done" if rc == 0 else "failed"
            except asyncio.CancelledError:
                bt.status = "killed"
                raise
            except Exception as exc:
                bt.status = "failed"
                bt.output_chunks.append(f"\n[reader error: {exc}]\n")
            finally:
                bt.finished_at = datetime.now(timezone.utc).isoformat()

        bt.reader_task = asyncio.create_task(_reader())

        if is_daemon:
            await asyncio.sleep(min(max(wait_ms, 50), 1000) / 1000.0)
            return bt, bt.reader_task.done()

        try:
            await asyncio.wait_for(asyncio.shield(bt.reader_task), timeout=max(wait_ms, 100) / 1000.0)
            return bt, True
        except asyncio.TimeoutError:
            return bt, False

    def list_tasks(self) -> list[dict[str, object]]:
        return [
            {
                "task_id": t.task_id,
                "command": t.command,
                "status": t.status,
                "exit_code": t.exit_code,
                "is_daemon": t.is_daemon,
                "started_at": t.started_at,
                "log_path": str(t.log_path) if t.log_path else "",
            }
            for t in self.tasks.values()
        ]

    def get_task(self, task_id: str) -> BackgroundTask | None:
        return self.tasks.get(task_id)

    async def send_input(self, task_id: str, data: str) -> bool:
        t = self.tasks.get(task_id)
        if t is None or t.process is None or t.process.stdin is None or t.status != "running":
            return False
        t.process.stdin.write(data.encode("utf-8"))
        await t.process.stdin.drain()
        return True

    async def kill_task(self, task_id: str) -> bool:
        t = self.tasks.get(task_id)
        if t is None:
            return False
        if t.process is not None:
            if t.process.stdin is not None and not t.process.stdin.is_closing():
                t.process.stdin.close()
            if t.process.returncode is None:
                t.process.kill()
                try:
                    await t.process.wait()
                except Exception:
                    pass
                t.status = "killed"
                t.finished_at = datetime.now(timezone.utc).isoformat()
            transport = getattr(t.process, "_transport", None)
            if transport is not None:
                transport.close()
        if t.reader_task is not None and not t.reader_task.done():
            t.reader_task.cancel()
            try:
                await t.reader_task
            except (asyncio.CancelledError, Exception):
                pass
        return True

    async def shutdown(self) -> None:
        for tid in list(self.tasks.keys()):
            t = self.tasks[tid]
            if t.status == "running":
                await self.kill_task(tid)


@dataclass
class ScheduledJob:
    """Represents a one-shot timer or recurring interval job."""

    job_id: str
    prompt: str
    interval_seconds: float
    recurring: bool
    max_iterations: int | None = None
    iterations: int = 0
    status: str = "active"  # active | completed | cancelled
    task: asyncio.Task[None] | None = None


class ScheduleManager:
    """Manages one-shot timers and recurring interval notifications."""

    def __init__(self) -> None:
        self.jobs: dict[str, ScheduledJob] = {}
        self.notifications: list[str] = []

    def schedule_timer(
        self,
        duration_seconds: float,
        prompt: str,
        *,
        on_fire: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> ScheduledJob:
        return self._create_job(
            interval_seconds=max(0.05, float(duration_seconds)),
            prompt=prompt,
            recurring=False,
            max_iterations=1,
            on_fire=on_fire,
        )

    def schedule_recurring(
        self,
        interval_seconds: float,
        prompt: str,
        *,
        max_iterations: int | None = None,
        on_fire: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> ScheduledJob:
        return self._create_job(
            interval_seconds=max(0.1, float(interval_seconds)),
            prompt=prompt,
            recurring=True,
            max_iterations=max_iterations,
            on_fire=on_fire,
        )

    def _create_job(
        self,
        *,
        interval_seconds: float,
        prompt: str,
        recurring: bool,
        max_iterations: int | None,
        on_fire: Callable[[str], Awaitable[None] | None] | None,
    ) -> ScheduledJob:
        jid = f"sched-{uuid.uuid4().hex[:8]}"
        job = ScheduledJob(
            job_id=jid,
            prompt=prompt,
            interval_seconds=interval_seconds,
            recurring=recurring,
            max_iterations=max_iterations,
        )
        self.jobs[jid] = job

        async def _runner() -> None:
            try:
                while True:
                    await asyncio.sleep(job.interval_seconds)
                    job.iterations += 1
                    self.notifications.append(prompt)
                    if on_fire is not None:
                        res = on_fire(prompt)
                        if asyncio.iscoroutine(res):
                            await res
                    if not job.recurring or (job.max_iterations is not None and job.iterations >= job.max_iterations):
                        job.status = "completed"
                        break
            except asyncio.CancelledError:
                job.status = "cancelled"
                raise
            except Exception:
                job.status = "failed"

        job.task = asyncio.create_task(_runner())
        return job

    def list_jobs(self) -> list[dict[str, object]]:
        return [
            {
                "job_id": j.job_id,
                "prompt": j.prompt,
                "interval_seconds": j.interval_seconds,
                "recurring": j.recurring,
                "iterations": j.iterations,
                "status": j.status,
            }
            for j in self.jobs.values()
        ]

    async def cancel_job(self, job_id: str) -> bool:
        j = self.jobs.get(job_id)
        if j is None:
            return False
        if j.task is not None and not j.task.done():
            j.task.cancel()
            try:
                await j.task
            except (asyncio.CancelledError, Exception):
                pass
        j.status = "cancelled"
        return True

    async def shutdown(self) -> None:
        for jid in list(self.jobs.keys()):
            await self.cancel_job(jid)
