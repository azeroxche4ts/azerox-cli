"""Tests for per-conversation brain/<conversation-id>/ storage and artifact layout."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from rich.console import Console

from azerox.app import AzeroxApp
from azerox.tasks.brain import ArtifactMetadata, ConversationBrain
from azerox.ui.terminal import TerminalUI


def test_conversation_brain_layout_artifacts_and_logs(tmp_path: Path) -> None:
    brain = ConversationBrain(tmp_path, "conv-001")
    root = brain.ensure_layout()
    assert root == tmp_path / "brain" / "conv-001"
    assert brain.scratch_dir.is_dir()
    assert brain.user_uploaded_dir.is_dir()
    assert brain.logs_dir.is_dir()
    assert brain.steps_dir.is_dir()
    assert brain.tasks_dir.is_dir()
    assert brain.messages_dir.is_dir()

    # Artifacts (.md + .meta.json)
    art = brain.write_artifact(
        "implementation_plan",
        "# Plan\n- Step 1\n",
        ArtifactMetadata(summary="Implementation plan", user_facing=True, request_feedback=True),
    )
    assert art.is_file()
    listed = brain.list_artifacts()
    assert len(listed) == 1
    assert listed[0][0].name == "implementation_plan.md"
    assert listed[0][1] is not None
    assert listed[0][1].user_facing is True
    assert listed[0][1].request_feedback is True

    # Scratch + User uploads
    scr = brain.scratch_path("helper.py")
    scr.write_text("print('hi')\n", encoding="utf-8")
    assert scr.parent == brain.scratch_dir

    src_upload = tmp_path / "input.png"
    src_upload.write_bytes(b"PNG")
    uploaded = brain.save_user_upload(src_upload)
    assert uploaded.parent == brain.user_uploaded_dir
    assert uploaded.read_bytes() == b"PNG"

    # Transcripts (compact + full), steps, tasks, messages
    long_text = "x" * 700
    brain.append_transcript("user", "hello")
    brain.append_transcript("assistant", long_text)
    compact_lines = [json.loads(line) for line in brain.transcript_path.read_text(encoding="utf-8").splitlines()]
    full_lines = [json.loads(line) for line in brain.transcript_full_path.read_text(encoding="utf-8").splitlines()]
    assert len(compact_lines) == 2 and compact_lines[1].get("truncated") is True
    assert len(full_lines) == 2 and len(full_lines[1]["content"]) == 700

    step_file = brain.record_step("step_1", "engineer", "Edit module", "done")
    assert step_file.is_file()
    task_log = brain.write_task_log("101", "Build succeeded")
    assert task_log.name == "task-101.log"
    msg_file = brain.record_message("orchestrator", "engineer", "Implement feature")
    assert msg_file.is_file()

    # Child conversation (/btw) isolation with parent reference
    child = brain.for_child_conversation("conv-001-btw")
    assert child.root != brain.root
    assert child.parent_brain_dir == brain.root


def test_app_brain_per_session_and_slash_command(tmp_path: Path) -> None:
    async def _run() -> None:
        ui = TerminalUI(console=Console(quiet=True))
        app = AzeroxApp(
            workspace=tmp_path,
            config_dir=tmp_path / "cfg",
            data_dir=tmp_path / "data",
            ui=ui,
        )
        await app.initialize()
        first_root = app.brain.root
        assert first_root.is_dir()
        assert await app.handle_input("/brain") is True

        await app.handle_input("/clear")
        assert app.brain.root != first_root
        assert app.brain.root.is_dir()

    asyncio.run(_run())
