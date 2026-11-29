"""Bounded, timeout-enforced shell and command execution."""

from __future__ import annotations

import asyncio
import os
import shlex
import time
from dataclasses import dataclass
from pathlib import Path

from azerox.config.secrets import redact_secrets


@dataclass
class CommandResult:
    """Structured output of a command execution."""

    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool = False
    truncated: bool = False


async def run_command_async(
    command: str | list[str],
    cwd: Path,
    *,
    timeout_seconds: int = 120,
    max_output_bytes: int = 65536,
    use_shell: bool = False,
    extra_secrets: list[str] | None = None,
) -> CommandResult:
    """Execute a command in `cwd` with timeout, output cap, and secret redaction."""
    if not cwd.is_dir():
        raise NotADirectoryError(f"Invalid workspace directory: {cwd}")

    cmd_display = command if isinstance(command, str) else " ".join(command)
    start = time.monotonic()

    if isinstance(command, list):
        proc = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    elif use_shell:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    else:
        parts = shlex.split(command, posix=(os.name != "nt"))
        try:
            proc = await asyncio.create_subprocess_exec(
                *parts,
                cwd=str(cwd),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError:
            if os.name != "nt":
                raise
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(cwd),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

    timed_out = False
    try:
        raw_out, raw_err = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
    except asyncio.TimeoutError:
        timed_out = True
        proc.kill()
        raw_out, raw_err = await proc.communicate()
    except asyncio.CancelledError:
        if proc.returncode is None:
            proc.kill()
            try:
                await proc.communicate()
            except Exception:
                pass
        raise

    duration_ms = round((time.monotonic() - start) * 1000, 1)
    truncated = len(raw_out) > max_output_bytes or len(raw_err) > max_output_bytes
    out_text = redact_secrets(raw_out[:max_output_bytes].decode("utf-8", errors="replace"), extra_secrets or ())
    err_text = redact_secrets(raw_err[:max_output_bytes].decode("utf-8", errors="replace"), extra_secrets or ())

    return CommandResult(
        command=cmd_display,
        exit_code=proc.returncode if proc.returncode is not None else -1,
        stdout=out_text,
        stderr=err_text,
        duration_ms=duration_ms,
        timed_out=timed_out,
        truncated=truncated,
    )
