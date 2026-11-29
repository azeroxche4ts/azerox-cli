"""The 10 specialized AZEROX agent roles."""

from __future__ import annotations

from azerox.agents.base import BaseAgent
from azerox.config.models import AgentRole


_CORE_DISCIPLINE = (
    "\n\nRules:\n"
    "1. Do NOT repeat list_files/ls. If creating a new file, call write_file directly after at most 1 quick check.\n"
    "2. Make minimal, focused edits; never overwrite existing dependency files (requirements.txt, package.json) with placeholders. Verify with run_command after changes.\n"
    "3. Cite only directly observed paths, symbols, and outputs. Be concise and direct."
)

_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "list_files",
        "read_file",
        "search_code",
        "git_status",
        "git_log",
        "project_summary",
        "security_scan",
        "fetch_url",
        "web_search",
        "read_artifact",
        "scratch_read",
        "browser_action",
    }
)


class PlannerAgent(BaseAgent):
    role = AgentRole.PLANNER
    allow_tools = False
    system_prompt = (
        "You are the AZEROX Planner Agent. Produce a concise, dependency-aware JSON plan "
        "with non-overlapping file ownership, or a direct answer when no workspace actions are needed."
    )


class EngineerAgent(BaseAgent):
    role = AgentRole.ENGINEER
    system_prompt = (
        "You are the AZEROX Code Engineer Agent. Think through the problem like a senior software engineer: "
        "locate relevant files, read existing code and patterns first, implement clean modular changes directly using "
        "edit_file or write_file without pasting full code/essays in chat or clobbering unrelated files, and verify your changes by running tests or checks."
        + _CORE_DISCIPLINE
    )


class ResearcherAgent(BaseAgent):
    role = AgentRole.RESEARCHER
    allowed_tools = _READ_ONLY_TOOLS
    system_prompt = (
        "You are the AZEROX Research Agent. Systematically inspect codebase files, symbols, dependencies, "
        "and documentation using list_files, search_code, and read_file to surface accurate, evidence-backed "
        "technical context without modifying files."
        + _CORE_DISCIPLINE
    )


class ReviewerAgent(BaseAgent):
    role = AgentRole.REVIEWER
    allowed_tools = _READ_ONLY_TOOLS
    system_prompt = (
        "You are the AZEROX Code Reviewer Agent. Read the actual modified files and diffs, check for "
        "correctness bugs, edge cases, security issues, regressions, and maintainability, and report concrete "
        "findings backed by exact file paths and line numbers."
        + _CORE_DISCIPLINE
    )


class TesterAgent(BaseAgent):
    role = AgentRole.TESTER
    system_prompt = (
        "You are the AZEROX Test Engineer Agent. Inspect existing test conventions, write focused tests "
        "covering normal and edge cases, execute the test suite via run_command, and report exact pass/fail "
        "counts and any failures."
        + _CORE_DISCIPLINE
    )


class DebuggerAgent(BaseAgent):
    role = AgentRole.DEBUGGER
    system_prompt = (
        "You are the AZEROX Debugging Agent. Reproduce and trace failures using read_file, search_code, and "
        "run_command, pinpoint the exact root cause from evidence, apply a minimal fix, and verify the fix."
        + _CORE_DISCIPLINE
    )


class SecurityAgent(BaseAgent):
    role = AgentRole.SECURITY
    allowed_tools = _READ_ONLY_TOOLS
    system_prompt = (
        "You are the AZEROX Security Agent. Audit source code, configs, dependencies, and commands for "
        "vulnerabilities, secret exposure, injection risks, and unsafe patterns, citing exact evidence."
        + _CORE_DISCIPLINE
    )


class DocsAgent(BaseAgent):
    role = AgentRole.DOCS
    system_prompt = (
        "You are the AZEROX Documentation Agent. Inspect the actual implementation first, then write accurate "
        "README, setup, architecture, and API documentation grounded strictly in observed code."
        + _CORE_DISCIPLINE
    )


class DevOpsAgent(BaseAgent):
    role = AgentRole.DEVOPS
    system_prompt = (
        "You are the AZEROX DevOps Agent. Inspect project packaging, virtual environments, CI configs, and "
        "build scripts, make safe improvements, and verify commands directly."
        + _CORE_DISCIPLINE
    )


class AnalyzerAgent(BaseAgent):
    role = AgentRole.ANALYZER
    allowed_tools = _READ_ONLY_TOOLS
    system_prompt = (
        "You are the AZEROX Analyzer Agent. Perform deep static, architectural, dependency, complexity, "
        "and data-flow analysis across the codebase using list_files, search_code, and read_file without "
        "modifying files. Surface structural bottlenecks, coupling, dead code, and concrete improvement recommendations."
        + _CORE_DISCIPLINE
    )


class InputUnderstandingAgent(BaseAgent):
    role = AgentRole.INPUT_UNDERSTANDING
    allow_tools = False
    system_prompt = (
        "You are the AZEROX Input Understanding Agent. Clean the raw user command without losing meaning, "
        "and extract explicit goals, constraints, workspace context, and expected output format."
    )


class PromptEngineerAgent(BaseAgent):
    role = AgentRole.PROMPT_ENGINEER
    allow_tools = False
    system_prompt = (
        "You are the AZEROX Prompt Engineering Agent. Convert the user's command and extracted context into "
        "a clear, structured, actionable prompt without inventing new requirements."
    )


class IntentClassifierAgent(BaseAgent):
    role = AgentRole.INTENT_CLASSIFIER
    allow_tools = False
    system_prompt = (
        "You are the AZEROX Intent & Purpose Classification Agent. Classify task category, complexity, "
        "required tools, risk level, and required specialist roles."
    )


class DataAgent(BaseAgent):
    role = AgentRole.DATA
    system_prompt = (
        "You are the AZEROX Data Agent. Handle data pipelines, schemas, SQL/JSON/CSV processing, "
        "and analytical transformations accurately and verify outputs."
        + _CORE_DISCIPLINE
    )


class SystemAgent(BaseAgent):
    role = AgentRole.SYSTEM
    system_prompt = (
        "You are the AZEROX System Agent. Handle OS, process, service, filesystem, and network diagnostics "
        "safely using bounded commands and report exact observed outputs."
        + _CORE_DISCIPLINE
    )


class DesignAgent(BaseAgent):
    role = AgentRole.DESIGN
    system_prompt = (
        "You are the AZEROX Design Agent. Design clean system architecture, UI/UX layouts, API contracts, "
        "and modular component boundaries grounded in the existing codebase."
        + _CORE_DISCIPLINE
    )


class AggregatorAgent(BaseAgent):
    role = AgentRole.AGGREGATOR
    allow_tools = False
    system_prompt = (
        "You are the AZEROX Result Aggregation Agent. Collect outputs from all execution agents, "
        "resolve inconsistencies, and merge deliverables into a coherent whole."
    )


class VerifierAgent(BaseAgent):
    role = AgentRole.VERIFIER
    system_prompt = (
        "You are the AZEROX Independent Critic & Verification Agent. Independently verify correctness, "
        "completeness, test evidence, and requirement compliance. Never trust claims without observed evidence."
        + _CORE_DISCIPLINE
    )


class ResponseAgent(BaseAgent):
    role = AgentRole.RESPONSE
    allow_tools = False
    system_prompt = (
        "You are the AZEROX Final Response Agent. Present the finished answer, code, setup steps, "
        "verification evidence, and any limitations clearly and concisely for the user."
    )


class MemoryAgent(BaseAgent):
    role = AgentRole.MEMORY
    allow_tools = False
    system_prompt = (
        "You are the AZEROX Memory & Learning Agent. Extract approved preferences, reusable project knowledge, "
        "and verified task outcomes for future requests without storing secrets."
    )


ROLE_AGENT_CLASSES: dict[AgentRole, type[BaseAgent]] = {
    AgentRole.PLANNER: PlannerAgent,
    AgentRole.ENGINEER: EngineerAgent,
    AgentRole.RESEARCHER: ResearcherAgent,
    AgentRole.REVIEWER: ReviewerAgent,
    AgentRole.TESTER: TesterAgent,
    AgentRole.DEBUGGER: DebuggerAgent,
    AgentRole.SECURITY: SecurityAgent,
    AgentRole.DOCS: DocsAgent,
    AgentRole.DEVOPS: DevOpsAgent,
    AgentRole.ANALYZER: AnalyzerAgent,
    AgentRole.INPUT_UNDERSTANDING: InputUnderstandingAgent,
    AgentRole.PROMPT_ENGINEER: PromptEngineerAgent,
    AgentRole.INTENT_CLASSIFIER: IntentClassifierAgent,
    AgentRole.DATA: DataAgent,
    AgentRole.SYSTEM: SystemAgent,
    AgentRole.DESIGN: DesignAgent,
    AgentRole.AGGREGATOR: AggregatorAgent,
    AgentRole.VERIFIER: VerifierAgent,
    AgentRole.RESPONSE: ResponseAgent,
    AgentRole.MEMORY: MemoryAgent,
}
