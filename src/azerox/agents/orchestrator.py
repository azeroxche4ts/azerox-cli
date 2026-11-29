"""Central Multi-Agent Orchestrator coordinating planning, execution, and verification."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
import uuid

from azerox.agents.base import ActivityCallback, AgentResult, BaseAgent
from azerox.agents.pipeline import MultiStagePipeline
from azerox.agents.roles import ROLE_AGENT_CLASSES
from azerox.config.models import AgentRole, AzeroxConfig
from azerox.providers.base import (
    ChatMessage,
    ProviderAuthError,
    ProviderError,
    ProviderResponse,
    ProviderUnavailableError,
    TokenUsage,
)
from azerox.routing.policies import RoutingRequest
from azerox.routing.router import ModelRouter
from azerox.skills.manager import SkillManager
from azerox.tasks.persistence import StateStore
from azerox.tasks.scheduler import TaskGraph, TaskNode, TaskScheduler, TaskStatus
from azerox.tools.toolbox import Toolbox
from azerox.workspace.scanner import WorkspaceScanner

ChecklistCallback = Callable[[list[tuple[str, str, str]]], None]

_JSON_BLOCK_RE = re.compile(r"```json\s*(\[.*?\]|\{.*?\})\s*```", re.DOTALL)

_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|yo|hiya|sup|greetings|good\s+(?:morning|afternoon|evening)|"
    r"thanks|thank\s+you|thx|ok|okay|how\s+are\s+you|who\s+are\s+you|what\s+can\s+you\s+do|"
    r"tell\s+me\s+about\s+(?:you|yourself)|introduce\s+yourself|what\s+are\s+you)[!?. ]*$",
    re.IGNORECASE,
)


def _is_conversational_greeting(goal: str) -> bool:
    stripped = goal.strip()
    if _GREETING_RE.match(stripped):
        return True
    words = stripped.split()
    code_hints = (".py", ".js", ".ts", ".sh", "/", "git", "install", "fix", "build", "create", "audit", "test", "debug", "refactor")
    if len(words) <= 2 and not any(h in stripped.lower() for h in code_hints):
        return True
    return False


def _fallback_plan_for_goal(goal: str, enabled_roles: set[str]) -> list[TaskNode]:
    """Choose a goal-appropriate fallback plan instead of always running a 3-step dev pipeline."""
    lower = goal.lower()

    def _pick(role: AgentRole, title: str) -> list[TaskNode]:
        chosen = role.value if role.value in enabled_roles else AgentRole.ENGINEER.value
        return [TaskNode(id="t1", role=chosen, title=title, description=goal, max_retries=0)]

    build_verbs = (
        "implement",
        "create",
        "build",
        "built",
        "make ",
        "develop",
        "generate",
        "add ",
        "refactor",
        "write code",
        "write ",
        "modify",
        "update ",
        "fix ",
    )
    has_build_intent = any(v in lower for v in build_verbs)

    if any(k in lower for k in ("security", "vulnerab", "audit", "cve", "xss", "sqli", "secret", "pentest")) and not has_build_intent:
        return _pick(AgentRole.SECURITY, "Analyze security question")
    if any(k in lower for k in ("traceback", "exception", "stack trace", "crash", "failing", "debug")) and not has_build_intent:
        return _pick(AgentRole.DEBUGGER, "Diagnose issue")
    if any(k in lower for k in ("readme", "documentation", "document ")) and not has_build_intent:
        return _pick(AgentRole.DOCS, "Handle documentation request")
    if any(k in lower for k in ("pytest", "unit test", "run test", "test suite")) and not has_build_intent:
        return _pick(AgentRole.TESTER, "Run or analyze tests")
    if any(k in lower for k in ("analyze ", "analysis", "complexity", "dependency", "dependencies")) and not has_build_intent:
        return _pick(AgentRole.ANALYZER, "Analyze codebase structure and dependencies")
    if any(k in lower for k in ("docker", "ci/cd", "deploy", "packaging", "install.sh", "install ", "git clone", "github.com/", "pip install")) and not has_build_intent:
        return _pick(AgentRole.DEVOPS, "Handle DevOps / installation task")
    if not has_build_intent and (
        goal.strip().endswith("?")
        or lower.startswith(("what ", "how ", "why ", "who ", "where ", "when ", "explain ", "summarize ", "compare ", "tell me"))
    ):
        return _pick(AgentRole.RESEARCHER, "Analyze and answer question")

    nodes = [
        TaskNode(
            id="t1",
            role=AgentRole.RESEARCHER.value,
            title="Inspect codebase",
            description=f"Inspect workspace context relevant to: {goal}",
        ),
        TaskNode(
            id="t2",
            role=AgentRole.ENGINEER.value,
            title="Implement solution",
            description=goal,
            dependencies=["t1"],
        ),
        TaskNode(
            id="t3",
            role=AgentRole.REVIEWER.value,
            title="Verify and review",
            description=f"Review changes and verify acceptance criteria for: {goal}",
            dependencies=["t2"],
        ),
    ]
    filtered = [n for n in nodes if n.role in enabled_roles]
    return filtered or [nodes[1]]


@dataclass
class OrchestrationReport:
    """Final synthesized outcome of a multi-agent run."""

    task_id: str
    goal: str
    success: bool
    summary: str
    subtask_results: list[AgentResult] = field(default_factory=list)
    total_usage: TokenUsage = field(default_factory=TokenUsage)


class MultiAgentOrchestrator:
    """Decomposes goals, schedules specialized agents, enforces budgets, and verifies results."""

    def __init__(
        self,
        config: AzeroxConfig,
        router: ModelRouter,
        toolbox: Toolbox,
        scanner: WorkspaceScanner,
        store: StateStore | None = None,
        skills: SkillManager | None = None,
    ) -> None:
        self.config = config
        self.router = router
        self.toolbox = toolbox
        self.scanner = scanner
        self.store = store
        self.skills = skills
        self.history: list[ChatMessage] = []
        self._subagents: dict[str, tuple[AgentRole, BaseAgent]] = {}
        self.toolbox.subagent_invoker = self._invoke_subagent_tool
        self.toolbox.message_router = self._route_subagent_message

    async def _invoke_subagent_tool(self, role_name: str, prompt: str) -> tuple[str, str]:
        try:
            role = AgentRole(role_name)
        except ValueError:
            role = AgentRole.RESEARCHER
        agent = self._build_agent(role)
        sub_id = f"sub_{uuid.uuid4().hex[:8]}"
        self._subagents[sub_id] = (role, agent)
        res = await agent.run(prompt, context=self._workspace_brief())
        return sub_id, res.output

    async def _route_subagent_message(self, recipient: str, message: str) -> str:
        entry = self._subagents.get(recipient)
        if entry is None:
            return f"Message recorded for {recipient} (no active subagent instance with that ID)."
        _, agent = entry
        res = await agent.run(message, context=self._workspace_brief())
        return res.output

    def clear_history(self) -> None:
        self.history.clear()

    def _append_history(self, user_text: str, assistant_text: str) -> None:
        self.history.append(ChatMessage(role="user", content=user_text[:2000]))
        self.history.append(ChatMessage(role="assistant", content=assistant_text[:2000]))
        if len(self.history) > 16:
            self.history = self.history[-16:]

    def _build_agent(self, role: AgentRole) -> BaseAgent:
        cls = ROLE_AGENT_CLASSES.get(role, ROLE_AGENT_CLASSES[AgentRole.ENGINEER])
        acfg = self.config.agents.get(role.value)
        raw_max_tok = acfg.max_tokens if acfg else 2048
        max_tok = max(raw_max_tok, 8192) if role in (AgentRole.ENGINEER, AgentRole.DESIGN) else raw_max_tok
        return cls(
            router=self.router,
            toolbox=self.toolbox,
            max_iterations=self.config.max_iterations,
            timeout_seconds=acfg.timeout_seconds if acfg else 600,
            temperature=acfg.temperature if acfg else 0.2,
            max_tokens=max_tok,
        )

    def _recent_history_block(self, limit: int = 4, max_chars: int = 240) -> str:
        if not self.history:
            return ""
        recent = self.history[-limit:]
        return "[Recent Conversation]\n" + "\n".join(
            f"{m.role}: {m.content[:max_chars]}" for m in recent
        )

    def _workspace_brief(self) -> str:
        summary = self.scanner.summarize()
        return (
            f"Workspace: {summary.root}\n"
            f"Git repo: {summary.is_git_repo}\n"
            f"Languages: {', '.join(summary.languages) or 'none detected'}\n"
            f"Frameworks: {', '.join(summary.frameworks) or 'none detected'}\n"
            f"Key files: {', '.join(summary.key_files) or 'none'}"
        )

    async def _answer_direct(
        self,
        goal: str,
        *,
        task_id: str,
        session_id: str,
        on_activity: ActivityCallback | None = None,
        on_stream: Callable[[str], None] | None = None,
    ) -> OrchestrationReport:
        """Handle conversational or direct general questions without a dev pipeline."""
        provider, model, _ = self.router.get_provider_and_model(
            RoutingRequest(role=AgentRole.PLANNER, require_tools=False)
        )
        if on_activity:
            on_activity("ASSISTANT", f"Answering directly on {provider.name}/{model}")
        skills_summary = self.skills.catalog_summary() if self.skills is not None else ""
        sys_content = (
            "You are Azerox CLI, an intelligent, versatile AI assistant. "
            "Analyze the user's question and answer directly, clearly, and concisely. "
            "Only discuss codebase engineering if the user asks about the codebase."
        )
        if skills_summary:
            sys_content += (
                "\n\nYou have automatic access to the following installed skills "
                "(users do not need to tell you skill names/paths):\n"
                f"{skills_summary}"
            )
        messages = [
            ChatMessage(
                role="system",
                content=sys_content,
            ),
            *self.history,
            ChatMessage(role="user", content=goal),
        ]
        try:
            tried: set[tuple[str, str]] = set()
            while True:
                tried.add((provider.name, model))
                try:
                    if on_stream is not None:
                        parts: list[str] = []
                        stream_usage = TokenUsage()
                        async for ev in provider.stream(messages, model, temperature=0.4, max_tokens=2048):
                            if ev.delta_text:
                                parts.append(ev.delta_text)
                                on_stream(ev.delta_text)
                            if ev.usage is not None:
                                stream_usage = ev.usage
                        resp = ProviderResponse(
                            content="".join(parts),
                            model=model,
                            provider=provider.name,
                            usage=stream_usage,
                        )
                    else:
                        resp = await provider.generate(messages, model, temperature=0.4, max_tokens=2048)
                    break
                except Exception as exc:
                    if (
                        self.router.config.default_provider.lower() != "auto"
                        and self.router.config.default_model.lower() != "auto"
                    ):
                        raise
                    nxt = await self.router.next_fallback_async(
                        AgentRole.PLANNER,
                        tried,
                        current_provider=provider.name,
                        current_model=model,
                        skip_same_provider=isinstance(exc, (ProviderAuthError, ProviderUnavailableError)),
                    )
                    if nxt is None:
                        raise
                    provider, model = nxt
                    if on_activity:
                        on_activity("ASSISTANT", f"Provider error ({exc}), switching to {provider.name}/{model}")
            usage = resp.usage
            self._append_history(goal, resp.content)
            if self.store is not None:
                pt = usage.prompt_tokens
                ct = usage.completion_tokens
                estimated = False
                if pt == 0 and goal:
                    pt = max(1, len(goal) // 4)
                    estimated = True
                if ct == 0 and resp.content:
                    ct = max(1, len(resp.content) // 4)
                    estimated = True
                await self.store.record_usage(
                    session_id,
                    task_id,
                    "assistant",
                    provider.name,
                    model,
                    pt,
                    ct,
                    0.0 if provider.name == "ollama" else usage.cost_usd,
                    status="ok",
                    category="general",
                    is_estimated=estimated,
                )
                await self.store.update_task(task_id, "done", resp.content)
            return OrchestrationReport(
                task_id=task_id,
                goal=goal,
                success=True,
                summary=resp.content,
                subtask_results=[
                    AgentResult(
                        role="assistant",
                        success=True,
                        output=resp.content,
                        provider=provider.name,
                        model=model,
                        usage=usage,
                    )
                ],
                total_usage=usage,
            )
        except Exception as exc:
            err_msg = f"[{provider.name}] {exc}"
            if self.store is not None:
                await self.store.update_task(task_id, "failed", err_msg)
            return OrchestrationReport(
                task_id=task_id,
                goal=goal,
                success=False,
                summary=err_msg,
            )

    async def plan_goal(
        self,
        goal: str,
        on_activity: ActivityCallback | None = None,
        *,
        analysis_context: str = "",
    ) -> list[TaskNode]:
        """Analyze the user's request and produce a tailored plan (1 to 5 tasks)."""
        if on_activity:
            on_activity("PLANNER", "Analyzing request and planning approach")

        planner = self._build_agent(AgentRole.PLANNER)
        planner.max_tokens = min(planner.max_tokens, 1024)
        history_block = self._recent_history_block()
        history_ctx = f"{history_block}\n\n" if history_block else ""
        plan_mode_note = (
            "MODE=PLAN (read-only): schedule only read-only roles (researcher/analyzer/security).\n\n"
            if self.config.execution_mode.value == "plan"
            else ""
        )
        ws_block = "" if "Workspace Context:" in goal else f"{self._workspace_brief()}\n\n"
        analysis_block = f"[Analysis]\n{analysis_context[:900]}\n\n" if analysis_context else ""
        skills_summary = self.skills.catalog_summary(compact=True) if self.skills is not None else ""
        skills_block = f"{skills_summary}\n\n" if skills_summary else ""
        plan_prompt = (
            f"{ws_block}"
            f"{history_ctx}"
            f"{analysis_block}"
            f"{skills_block}"
            f"{plan_mode_note}"
            f"Request: {goal}\n\n"
            "Return ONLY a ```json ... ``` block:\n"
            '- Non-coding/general question: {"mode": "direct", "answer": "..."}\n'
            "- Single-file/HTML/landing-page/focused build: 1-item JSON array with role 'engineer' (do NOT add a separate 'design' essay step before 'engineer').\n"
            "- Multi-step build/fix/refactor: up to 5 dependency-ordered items with non-overlapping owned_paths.\n"
            "Array item keys: id, role (researcher|analyzer|data|system|design|engineer|tester|reviewer|security|docs|devops|debugger), "
            "title, description, dependencies (list), owned_paths (list)."
        )
        self._last_direct_answer: str | None = None
        self._last_plan_usage: TokenUsage = TokenUsage()
        try:
            res = await planner.run(plan_prompt, on_activity=on_activity)
            self._last_plan_usage = res.usage
            m = _JSON_BLOCK_RE.search(res.output)
            if m:
                raw = json.loads(m.group(1))
                if isinstance(raw, dict) and raw.get("mode") == "direct" and raw.get("answer"):
                    self._last_direct_answer = str(raw["answer"])
                    return []
                if isinstance(raw, list) and raw:
                    nodes: list[TaskNode] = []
                    for i, item in enumerate(raw):
                        role_val = str(item.get("role", "engineer")).lower()
                        if role_val not in {r.value for r in AgentRole}:
                            role_val = AgentRole.ENGINEER.value
                        if self.config.agents.get(role_val) and not self.config.agents[role_val].enabled:
                            role_val = AgentRole.ENGINEER.value
                        nodes.append(
                            TaskNode(
                                id=str(item.get("id", f"t{i + 1}")),
                                role=role_val,
                                title=str(item.get("title", f"Step {i + 1}")),
                                description=str(item.get("description", goal)),
                                dependencies=[str(d) for d in item.get("dependencies", [])],
                                owned_paths=[str(p) for p in item.get("owned_paths", [])],
                                priority=i + 1,
                                max_retries=0,
                            )
                        )
                    return nodes
        except Exception:
            pass

        enabled_roles = {
            r.value
            for r in AgentRole
            if self.config.agents.get(r.value) is None or self.config.agents[r.value].enabled
        }
        return _fallback_plan_for_goal(goal, enabled_roles)

    async def answer_btw(
        self,
        question: str,
        *,
        parent_brain_dir: Path | None = None,
    ) -> str:
        """Answer a /btw side-question with read-only access to parent brain/ without mutating history."""
        provider, model, _ = self.router.get_provider_and_model(
            RoutingRequest(role=AgentRole.PLANNER, require_tools=False)
        )
        parent_notes: list[str] = []
        if parent_brain_dir is not None and parent_brain_dir.is_dir():
            arts = sorted(parent_brain_dir.glob("*.md"))[:5]
            for art in arts:
                parent_notes.append(f"[Parent artifact: {art.name}]\n{art.read_text(encoding='utf-8', errors='replace')[:800]}")
        sys_txt = (
            "You are Azerox CLI answering an isolated /btw side question. "
            "Answer concisely and do not modify workspace files."
        )
        if parent_notes:
            sys_txt += "\n\n" + "\n\n".join(parent_notes)
        messages = [
            ChatMessage(role="system", content=sys_txt),
            *self.history[-6:],
            ChatMessage(role="user", content=question),
        ]
        resp = await provider.generate(messages, model, temperature=0.3, max_tokens=1024)
        return resp.content

    async def execute_goal(
        self,
        goal: str,
        *,
        session_id: str = "default",
        on_activity: ActivityCallback | None = None,
        on_checklist: ChecklistCallback | None = None,
        on_stream: Callable[[str], None] | None = None,
    ) -> OrchestrationReport:
        """Analyze request, then answer directly or run a tailored multi-agent workflow."""
        task_id = f"task_{session_id}"
        if self.store is not None:
            task_id = await self.store.create_task(session_id, goal[:80], goal)
            await self.store.update_task(task_id, "running")

        if _is_conversational_greeting(goal):
            return await self._answer_direct(
                goal,
                task_id=task_id,
                session_id=session_id,
                on_activity=on_activity,
                on_stream=on_stream,
            )

        # Stages 1-4: Capture & Ground -> Extract Intent/Constraints -> Resolve Ambiguity -> Structured Prompt
        ws_brief = self._workspace_brief()
        understanding = MultiStagePipeline.understand_input(goal, ws_brief)
        iu_cfg = self.config.agents.get(AgentRole.INPUT_UNDERSTANDING.value)
        if (iu_cfg is None or iu_cfg.enabled) and MultiStagePipeline.should_refine_input(goal):
            skills_brief = self.skills.catalog_summary(compact=True) if self.skills is not None else ""
            understanding = await MultiStagePipeline.refine_understanding_async(
                self.router,
                understanding,
                history_block=self._recent_history_block(),
                workspace_brief=ws_brief,
                skills_summary=skills_brief,
            )
        if understanding.needs_clarification and self.toolbox.question_handler is not None:
            chosen = await self.toolbox.question_handler(
                understanding.clarification_question,
                understanding.clarification_options,
            )
            if chosen:
                understanding.goal = f"{understanding.goal} — Clarification: {chosen}"
        classification = MultiStagePipeline.classify_intent(understanding.goal)
        optimized_goal = MultiStagePipeline.optimize_prompt(understanding, ws_brief)

        total_usage = TokenUsage()
        analysis_context = ""
        analyzer_cfg = self.config.agents.get(AgentRole.ANALYZER.value)
        if analyzer_cfg is None or analyzer_cfg.enabled:
            MultiStagePipeline.emit_stage(
                on_activity,
                "ANALYZER",
                "Task classified",
            )
            analysis_context = (
                f"Category: {classification.category} | Complexity: {classification.complexity} | "
                f"Risk: {classification.risk} | Recommended roles: {', '.join(classification.recommended_roles)}\n"
                f"Required tools: {', '.join(classification.required_tools)}"
            )

        nodes = await self.plan_goal(optimized_goal, on_activity=on_activity, analysis_context=analysis_context)
        if nodes:
            MultiStagePipeline.emit_stage(
                on_activity,
                "PLANNER",
                f"{len(nodes)} subtask(s) created",
            )
        if not nodes and getattr(self, "_last_direct_answer", None):
            answer = self._last_direct_answer or ""
            plan_usage = getattr(self, "_last_plan_usage", TokenUsage())
            self._last_direct_answer = None
            if self.store is not None:
                await self.store.update_task(task_id, "done", answer)
            return OrchestrationReport(
                task_id=task_id,
                goal=goal,
                success=True,
                summary=answer,
                total_usage=plan_usage,
            )
        graph = TaskGraph(nodes)

        def _emit_checklist() -> None:
            if on_checklist is not None:
                on_checklist([(n.role, n.title, str(n.status.value)) for n in graph.nodes.values()])

        results: list[AgentResult] = []
        ws_brief = self._workspace_brief()
        matched_skills = self.skills.match_for_goal(goal, limit=2) if self.skills is not None else []
        matched_ctx = "\n\n".join(
            f"[Installed Skill: {s.name} ({s.path})]\n{s.read_instructions(max_chars=1500)}"
            for s in matched_skills
        )
        skills_catalog = self.skills.catalog_summary(compact=True) if self.skills is not None else ""
        skill_ctx = "\n\n".join(p for p in (matched_ctx, skills_catalog) if p)
        history_ctx = self._recent_history_block()

        async def _run_node(node: TaskNode, dep_outputs: dict[str, str]) -> str:
            if total_usage.cost_usd >= self.config.cost_budget_usd > 0:
                raise RuntimeError(f"Cost budget (${self.config.cost_budget_usd:.2f}) exceeded")

            _emit_checklist()
            role = AgentRole(node.role)
            agent = self._build_agent(role)
            dep_ctx = "\n\n".join(f"[{k} output]\n{v[:1600]}" for k, v in dep_outputs.items())
            ownership_note = (
                f"Owned paths: {', '.join(node.owned_paths)}" if node.owned_paths else ""
            )
            full_ctx = "\n\n".join(p for p in (ws_brief, history_ctx, skill_ctx, ownership_note, dep_ctx) if p)

            if self.store is not None:
                await self.store.record_message(task_id, "orchestrator", role.value, node.description)

            res = await agent.run(node.description, context=full_ctx, on_activity=on_activity)
            results.append(res)
            total_usage.prompt_tokens += res.usage.prompt_tokens
            total_usage.completion_tokens += res.usage.completion_tokens
            total_usage.total_tokens += res.usage.total_tokens
            total_usage.cost_usd = round(total_usage.cost_usd + res.usage.cost_usd, 6)

            if self.store is not None:
                await self.store.upsert_subtask(
                    subtask_id=f"{task_id}_{node.id}",
                    task_id=task_id,
                    role=node.role,
                    title=node.title,
                    description=node.description,
                    dependencies=node.dependencies,
                    owned_paths=node.owned_paths,
                    status="done" if res.success else "failed",
                    result=res.output,
                    provider=res.provider,
                    model=res.model,
                )
                pt = res.usage.prompt_tokens
                ct = res.usage.completion_tokens
                estimated = False
                if pt == 0 and node.description:
                    pt = max(1, len(node.description) // 4)
                    estimated = True
                if ct == 0 and res.output:
                    ct = max(1, len(res.output) // 4)
                    estimated = True
                await self.store.record_usage(
                    session_id,
                    task_id,
                    role.value,
                    res.provider,
                    res.model,
                    pt,
                    ct,
                    0.0 if res.provider == "ollama" else res.usage.cost_usd,
                    status="ok" if res.success else "failed",
                    category=classification.category,
                    is_estimated=estimated,
                )

            if not res.success:
                node.status = TaskStatus.FAILED
                _emit_checklist()
                raise RuntimeError(res.output)
            node.status = TaskStatus.DONE
            _emit_checklist()
            return res.output

        scheduler = TaskScheduler(
            max_parallel=self.config.max_parallel_agents,
            sequential=self.config.low_memory_mode,
        )
        await scheduler.run(graph, _run_node)
        _emit_checklist()

        # Stages 9-11: Result Aggregation, Independent Verification & Correction Retry
        verification = MultiStagePipeline.verify_graph(graph)
        retriable_ids = [
            nid
            for nid in verification.failed_node_ids
            if not any(
                marker in (graph.nodes[nid].error or "").lower()
                for marker in ("timed out", "rate limited", "no enabled provider")
            )
        ]
        if not verification.meets_requirements and retriable_ids:
            MultiStagePipeline.emit_stage(
                on_activity,
                "VERIFIER",
                f"Detected {len(retriable_ids)} failed subtask(s); running targeted retry",
            )
            for node in graph.nodes.values():
                if node.id in retriable_ids and node.status == TaskStatus.FAILED:
                    node.status = TaskStatus.PENDING
                    node.error = ""
                elif node.status == TaskStatus.CANCELLED:
                    node.status = TaskStatus.PENDING
                    node.error = ""
            await scheduler.run(graph, _run_node)
            verification = MultiStagePipeline.verify_graph(graph)

        all_ok = verification.meets_requirements
        provider_by_role = {
            r.role: f"{r.provider}/{r.model}" for r in results
        }
        final_summary = MultiStagePipeline.aggregate_and_format(graph, provider_by_role, verification)
        if all_ok:
            self._append_history(goal, final_summary)
        if self.store is not None:
            await self.store.update_task(task_id, "done" if all_ok else "failed", final_summary)

        return OrchestrationReport(
            task_id=task_id,
            goal=goal,
            success=all_ok,
            summary=final_summary,
            subtask_results=results,
            total_usage=total_usage,
        )
