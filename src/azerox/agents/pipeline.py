"""Pre-built 13-stage multi-agent orchestration pipeline for AZEROX.

Design principle:
  analyze first -> orchestrate second -> execute third -> verify before delivery.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from azerox.agents.base import ActivityCallback
from azerox.config.models import AgentRole
from azerox.tasks.scheduler import TaskGraph, TaskStatus


@dataclass
class UnderstandingResult:
    """Stage 1-2 output: cleaned command, goal, constraints, and expected output."""

    raw_command: str
    cleaned_command: str
    goal: str
    constraints: list[str] = field(default_factory=list)
    expected_output: str = "Actionable, verified response"


@dataclass
class IntentClassification:
    """Stage 4 output: category, complexity, risk, required tools, and specialist roles."""

    category: str
    complexity: str  # low | medium | high
    risk: str  # low | medium | high
    required_tools: list[str] = field(default_factory=list)
    recommended_roles: list[str] = field(default_factory=list)


@dataclass
class VerificationResult:
    """Stage 10 output: independent verification & requirement compliance."""

    meets_requirements: bool
    issues: list[str] = field(default_factory=list)
    failed_node_ids: list[str] = field(default_factory=list)
    notes: str = ""


class MultiStagePipeline:
    """Pre-built pipeline stages supporting analysis, optimization, classification, aggregation, and verification."""

    @staticmethod
    def capture_command(raw_input: str) -> str:
        """Stage 1 (Input Agent): capture and normalize whitespace without losing meaning."""
        return " ".join(raw_input.strip().split()) if "\n" not in raw_input else raw_input.strip()

    @staticmethod
    def understand_input(command: str, workspace_brief: str = "") -> UnderstandingResult:
        """Stage 2 (Input Understanding Agent): extract goal, constraints, and expected output."""
        cleaned = MultiStagePipeline.capture_command(command)
        lower = cleaned.lower()
        constraints: list[str] = []
        if any(w in lower for w in ("without modifying", "read-only", "don't edit", "do not edit", "only explain")):
            constraints.append("read-only: do not modify workspace files")
        if any(w in lower for w in ("secure", "security", "safe", "no secret")):
            constraints.append("enforce security and secret hygiene")
        if any(w in lower for w in ("test", "pytest", "verify")):
            constraints.append("verify with tests/commands and report exact results")

        expected = "Complete, verified answer"
        if any(w in lower for w in ("build", "create", "implement", "write", "fix", "refactor")):
            expected = "Implemented code/files with verification evidence"
        elif any(w in lower for w in ("analyze", "audit", "review")):
            expected = "Evidence-backed analysis report"

        return UnderstandingResult(
            raw_command=command,
            cleaned_command=cleaned,
            goal=cleaned,
            constraints=constraints,
            expected_output=expected,
        )

    @staticmethod
    def optimize_prompt(understanding: UnderstandingResult, workspace_brief: str = "") -> str:
        """Stage 3 (Prompt Optimizer): build a structured prompt without inventing requirements."""
        parts = [f"Objective: {understanding.goal}"]
        if understanding.constraints:
            parts.append("Constraints:\n- " + "\n- ".join(understanding.constraints))
        parts.append(f"Expected Deliverable: {understanding.expected_output}")
        if workspace_brief:
            parts.append(f"Workspace Context:\n{workspace_brief}")
        return "\n\n".join(parts)

    @staticmethod
    def classify_intent(command: str) -> IntentClassification:
        """Stage 4 (Intent & Purpose Classifier): classify category, complexity, risk, tools, and roles."""
        lower = command.lower()
        tools: list[str] = ["list_files", "read_file", "search_code"]
        roles: list[str] = []
        category = "general"
        complexity = "low"
        risk = "low"

        if any(k in lower for k in ("secure", "security", "vulnerab", "audit", "cve", "xss", "sqli", "pentest")):
            category = "security"
            roles.append(AgentRole.SECURITY.value)
            risk = "medium"
        if any(k in lower for k in ("data", "csv", "json", "sql", "database", "etl", "analytics")):
            if category == "general":
                category = "data"
            roles.append(AgentRole.DATA.value)
        if any(k in lower for k in ("design", "ui", "ux", "layout", "banner", "architecture", "diagram")):
            if category == "general":
                category = "design"
            roles.append(AgentRole.DESIGN.value)
        if any(k in lower for k in ("system", "network", "port", "process", "linux", "shell", "service")):
            if category == "general":
                category = "system"
            roles.append(AgentRole.SYSTEM.value)
            tools.append("run_command")
        if any(k in lower for k in ("build", "implement", "create", "fix", "refactor", "write", "add ")):
            category = "coding" if category == "general" else category
            roles.extend([AgentRole.ENGINEER.value, AgentRole.TESTER.value])
            tools.extend(["write_file", "edit_file", "run_command"])
            complexity = "medium" if len(command.split()) < 15 else "high"
            risk = "medium"
        if any(k in lower for k in ("analyze", "analysis", "complexity", "dependency")):
            roles.append(AgentRole.ANALYZER.value)
        if any(k in lower for k in ("delete", "rm ", "drop ", "reset", "force")):
            risk = "high"
        if not roles:
            roles.append(AgentRole.RESEARCHER.value)

        return IntentClassification(
            category=category,
            complexity=complexity,
            risk=risk,
            required_tools=list(dict.fromkeys(tools)),
            recommended_roles=list(dict.fromkeys(roles)),
        )

    @staticmethod
    def verify_graph(graph: TaskGraph) -> VerificationResult:
        """Stage 10 (Independent Verification): check all task nodes for completion and errors."""
        failed_ids: list[str] = []
        issues: list[str] = []
        for node in graph.nodes.values():
            if node.status != TaskStatus.DONE:
                failed_ids.append(node.id)
                issues.append(f"{node.title} ({node.role}): {node.error or node.status.value}")
            elif not (node.result or "").strip():
                failed_ids.append(node.id)
                issues.append(f"{node.title} ({node.role}): empty output")

        return VerificationResult(
            meets_requirements=len(failed_ids) == 0,
            issues=issues,
            failed_node_ids=failed_ids,
            notes="All subtasks completed with output." if not failed_ids else "One or more subtasks require correction.",
        )

    @staticmethod
    def aggregate_and_format(
        graph: TaskGraph,
        provider_by_role: dict[str, str],
        verification: VerificationResult,
    ) -> str:
        """Stages 9 & 12 (Aggregator + Final Response): merge deliverables cleanly."""
        sections: list[str] = []
        for node in graph.nodes.values():
            prov_tag = provider_by_role.get(node.role, "")
            header_meta = f"{node.role} • {prov_tag}" if prov_tag else node.role
            body = node.result or node.error or "(no output)"
            sections.append(f"### {node.title} ({header_meta}) — {node.status.upper()}\n{body}")
        if not verification.meets_requirements and verification.issues:
            sections.append("### Verification Issues\n- " + "\n- ".join(verification.issues))
        return "\n\n".join(sections)

    @staticmethod
    def emit_stage(on_activity: ActivityCallback | None, stage: str, detail: str) -> None:
        if on_activity is not None:
            on_activity(stage, detail)
