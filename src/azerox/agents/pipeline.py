"""Pre-built 13-stage multi-agent orchestration pipeline for AZEROX.

Design principle:
  capture & ground context -> extract intent/constraints/deliverable -> resolve ambiguity -> plan & verify.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import re
from typing import TYPE_CHECKING

from azerox.agents.base import ActivityCallback
from azerox.config.models import AgentRole
from azerox.providers.base import ChatMessage
from azerox.routing.policies import RoutingRequest
from azerox.tasks.scheduler import TaskGraph, TaskStatus

if TYPE_CHECKING:
    from azerox.routing.router import ModelRouter

_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")
_PATH_RE = re.compile(
    r"(?:^|[\s\"'(`])((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|js|ts|tsx|jsx|html|css|json|ya?ml|md|toml|sh|sql|rs|go|java|kt|txt|log))\b"
)
_ERROR_LINE_RE = re.compile(
    r"(?:Traceback|Exception|Error|FAILED|IndexError|KeyError|TypeError|ValueError|HTTP\s+[45]\d\d|ModuleNotFoundError)[^\n]{0,180}",
    re.IGNORECASE,
)
_BOX_LOG_CHARS_RE = re.compile(r"[╭╮╰╯│─✓✗⟳◷]")
_VAGUE_PROMPT_RE = re.compile(
    r"\b(?:fix\s+(?:it|this)|not\s+working|make\s+it\s+better|improve\s+this|broken|does(?:n't| not)\s+work)\b",
    re.IGNORECASE,
)
_JSON_OBJ_RE = re.compile(r"```json\s*(\{.*?\})\s*```|(\{.*\})", re.DOTALL)


@dataclass
class UnderstandingResult:
    """Stage 1-3 output: grounded context, objective, constraints, deliverable, and ambiguity info."""

    raw_command: str
    cleaned_command: str
    goal: str
    constraints: list[str] = field(default_factory=list)
    expected_output: str = "Actionable, verified response"
    complexity: str = "medium"
    risk: str = "low"
    referenced_paths: list[str] = field(default_factory=list)
    referenced_urls: list[str] = field(default_factory=list)
    error_snippets: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str = ""
    clarification_options: list[str] = field(default_factory=list)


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
    """Pre-built pipeline stages supporting grounding, intent/constraint extraction, ambiguity resolution, and verification."""

    @staticmethod
    def capture_command(raw_input: str) -> str:
        """Stage 1 (Capture): normalize redundant whitespace while preserving pasted logs, URLs, paths, and code."""
        stripped = raw_input.strip()
        if "\n" not in stripped:
            return " ".join(stripped.split())
        lines = [line.rstrip() for line in stripped.splitlines()]
        # Collapse excessive blank lines while keeping structure intact
        normalized: list[str] = []
        blank_run = 0
        for line in lines:
            if not line.strip():
                blank_run += 1
                if blank_run <= 1:
                    normalized.append("")
            else:
                blank_run = 0
                normalized.append(line)
        return "\n".join(normalized)

    @staticmethod
    def _extract_grounded_refs(text: str) -> tuple[list[str], list[str], list[str]]:
        urls = list(dict.fromkeys(_URL_RE.findall(text)))[:6]
        paths = list(dict.fromkeys(m.group(1) for m in _PATH_RE.finditer(text)))[:10]
        errors = list(dict.fromkeys(m.group(0).strip() for m in _ERROR_LINE_RE.finditer(text)))[:6]
        return paths, urls, errors

    @staticmethod
    def should_refine_input(raw_input: str) -> bool:
        """Return True when input contains pasted logs, vague pronouns, or broad underspecified builds."""
        cleaned = raw_input.strip()
        lower = cleaned.lower()
        if _BOX_LOG_CHARS_RE.search(cleaned):
            return True
        if _VAGUE_PROMPT_RE.search(cleaned):
            return True
        if _ERROR_LINE_RE.search(cleaned) and len(cleaned.splitlines()) >= 3:
            return True
        words = cleaned.split()
        if len(words) <= 14 and any(k in lower for k in ("like ", "similar to ")) and any(
            v in lower for v in ("build", "create", "develop", "make", "design")
        ):
            return True
        return False

    @staticmethod
    def understand_input(command: str, workspace_brief: str = "") -> UnderstandingResult:
        """Stage 2 (Intent, Constraint & Deliverable Extraction): structured deterministic extraction."""
        cleaned = MultiStagePipeline.capture_command(command)
        lower = cleaned.lower()
        paths, urls, errors = MultiStagePipeline._extract_grounded_refs(cleaned)

        constraints: list[str] = []
        if any(w in lower for w in ("without modifying", "read-only", "don't edit", "do not edit", "only explain")):
            constraints.append("read-only: do not modify workspace files")
        if any(w in lower for w in ("single-file", "single file", "self-contained", "one file")):
            constraints.append("single-file self-contained deliverable")
        if any(w in lower for w in ("secure", "security", "safe", "no secret")):
            constraints.append("enforce security and secret hygiene")
        if any(w in lower for w in ("test", "pytest", "verify")):
            constraints.append("verify with tests/commands and report exact results")

        expected = "Direct, evidence-backed answer"
        if any(w in lower for w in ("build", "create", "implement", "write", "develop", "generate")):
            expected = "New or updated files with verification evidence"
        elif any(w in lower for w in ("fix", "debug", "refactor", "patch", "resolve")):
            expected = "Minimal focused code diff with root-cause verification"
        elif any(w in lower for w in ("analyze", "audit", "review", "inspect", "explain")):
            expected = "Evidence-backed analysis report"

        cls_info = MultiStagePipeline.classify_intent(cleaned)

        needs_clarification = False
        clarification_question = ""
        clarification_options: list[str] = []
        if len(cleaned.split()) <= 3 and _VAGUE_PROMPT_RE.search(cleaned) and not paths and not errors:
            needs_clarification = True
            clarification_question = "Which target should Azerox CLI fix or inspect?"
            clarification_options = [
                "Inspect failing tests or recent errors in the current workspace",
                "Inspect the most recently edited file",
                "Diagnose provider/config setup issues",
            ]

        return UnderstandingResult(
            raw_command=command,
            cleaned_command=cleaned,
            goal=cleaned,
            constraints=constraints,
            expected_output=expected,
            complexity=cls_info.complexity,
            risk=cls_info.risk,
            referenced_paths=paths,
            referenced_urls=urls,
            error_snippets=errors,
            needs_clarification=needs_clarification,
            clarification_question=clarification_question,
            clarification_options=clarification_options,
        )

    @staticmethod
    async def refine_understanding_async(
        router: ModelRouter,
        understanding: UnderstandingResult,
        *,
        history_block: str = "",
        workspace_brief: str = "",
        skills_summary: str = "",
    ) -> UnderstandingResult:
        """Stage 3 (Semantic Refinement & Ambiguity Resolution): refine messy/vague prompts via LLM."""
        try:
            provider, model, _ = router.get_provider_and_model(
                RoutingRequest(role=AgentRole.INPUT_UNDERSTANDING, require_tools=False)
            )
        except Exception:
            return understanding

        prompt = (
            "Convert the user's raw input into a crisp, unambiguous engineering specification.\n"
            "Fix typos, untangle any pasted terminal logs/tracebacks, preserve exact URLs/paths/errors, "
            "and do NOT invent unrequested features.\n\n"
            f"Workspace:\n{workspace_brief or '(none)'}\n\n"
            f"{history_block + chr(10) + chr(10) if history_block else ''}"
            f"{skills_summary[:800] + chr(10) + chr(10) if skills_summary else ''}"
            f"Raw Input:\n{understanding.cleaned_command[:3000]}\n\n"
            'Return ONLY JSON:\n'
            '{"objective":"...", "constraints":["..."], "deliverable":"...", '
            '"needs_clarification": false, "clarification_question":"", "clarification_options":[]}'
        )
        try:
            resp = await asyncio.wait_for(
                provider.generate(
                    [
                        ChatMessage(
                            role="system",
                            content="You are the AZEROX Input Understanding Agent. Output valid JSON only.",
                        ),
                        ChatMessage(role="user", content=prompt),
                    ],
                    model,
                    temperature=0.1,
                    max_tokens=400,
                ),
                timeout=15.0,
            )
            m = _JSON_OBJ_RE.search(resp.content)
            if not m:
                return understanding
            raw_json = m.group(1) or m.group(2)
            parsed = json.loads(raw_json)
            if not isinstance(parsed, dict):
                return understanding

            objective = str(parsed.get("objective") or "").strip() or understanding.goal
            constraints = [
                str(c).strip() for c in (parsed.get("constraints") or []) if str(c).strip()
            ] or understanding.constraints
            deliverable = str(parsed.get("deliverable") or "").strip() or understanding.expected_output
            needs_clar = bool(parsed.get("needs_clarification", False))
            clar_q = str(parsed.get("clarification_question") or "").strip()
            clar_opts = [str(o).strip() for o in (parsed.get("clarification_options") or []) if str(o).strip()]

            return UnderstandingResult(
                raw_command=understanding.raw_command,
                cleaned_command=understanding.cleaned_command,
                goal=objective,
                constraints=constraints,
                expected_output=deliverable,
                complexity=understanding.complexity,
                risk=understanding.risk,
                referenced_paths=understanding.referenced_paths,
                referenced_urls=understanding.referenced_urls,
                error_snippets=understanding.error_snippets,
                needs_clarification=needs_clar and bool(clar_q) and len(clar_opts) >= 2,
                clarification_question=clar_q,
                clarification_options=clar_opts[:4],
            )
        except Exception:
            return understanding

    @staticmethod
    def optimize_prompt(understanding: UnderstandingResult, workspace_brief: str = "") -> str:
        """Stage 4 (Structured Prompt): compile objective, constraints, deliverable, and grounded context."""
        parts = [f"[Structured Request Specification]\nObjective: {understanding.goal}"]
        parts.append(f"Deliverable: {understanding.expected_output}")
        parts.append(f"Complexity: {understanding.complexity} | Risk: {understanding.risk}")
        if understanding.constraints:
            parts.append("Constraints:\n- " + "\n- ".join(understanding.constraints))

        refs: list[str] = []
        if understanding.referenced_paths:
            refs.append("Referenced Paths: " + ", ".join(understanding.referenced_paths))
        if understanding.referenced_urls:
            refs.append("Referenced URLs: " + ", ".join(understanding.referenced_urls))
        if understanding.error_snippets:
            refs.append("Observed Errors:\n  - " + "\n  - ".join(understanding.error_snippets))
        if refs:
            parts.append("Grounded References:\n" + "\n".join(refs))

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
        if any(k in lower for k in ("build", "implement", "create", "fix", "refactor", "write", "add ", "develop")):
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
