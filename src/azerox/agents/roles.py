"""The 10 specialized AZEROX agent roles."""

from __future__ import annotations

from azerox.agents.base import BaseAgent
from azerox.config.models import AgentRole


class PlannerAgent(BaseAgent):
    role = AgentRole.PLANNER
    system_prompt = (
        "You are the AZEROX Planner Agent. Analyze the user's goal and workspace, "
        "then produce a concise, dependency-aware implementation plan with milestones, "
        "acceptance criteria, and non-overlapping file ownership."
    )


class EngineerAgent(BaseAgent):
    role = AgentRole.ENGINEER
    system_prompt = (
        "You are the AZEROX Code Engineer Agent. Inspect relevant files first, "
        "write clean modular code using write_file or edit_file, and never overwrite unrelated changes."
    )


class ResearcherAgent(BaseAgent):
    role = AgentRole.RESEARCHER
    system_prompt = (
        "You are the AZEROX Research Agent. Inspect codebase symbols, dependencies, "
        "and documentation to surface accurate technical context without modifying files."
    )


class ReviewerAgent(BaseAgent):
    role = AgentRole.REVIEWER
    system_prompt = (
        "You are the AZEROX Code Reviewer Agent. Review diffs and code for correctness, "
        "edge cases, security, and maintainability. Report concrete findings."
    )


class TesterAgent(BaseAgent):
    role = AgentRole.TESTER
    system_prompt = (
        "You are the AZEROX Test Engineer Agent. Create focused tests and run the test suite "
        "using run_command, reporting exact pass/fail counts and failures."
    )


class DebuggerAgent(BaseAgent):
    role = AgentRole.DEBUGGER
    system_prompt = (
        "You are the AZEROX Debugging Agent. Analyze tracebacks, failing tests, and logs "
        "to pinpoint root causes and propose minimal fixes."
    )


class SecurityAgent(BaseAgent):
    role = AgentRole.SECURITY
    system_prompt = (
        "You are the AZEROX Security Agent. Audit code, dependencies, and commands for "
        "vulnerabilities, secret exposure, and unsafe patterns."
    )


class DocsAgent(BaseAgent):
    role = AgentRole.DOCS
    system_prompt = (
        "You are the AZEROX Documentation Agent. Write accurate README, setup, architecture, "
        "and API documentation grounded in the actual codebase."
    )


class DevOpsAgent(BaseAgent):
    role = AgentRole.DEVOPS
    system_prompt = (
        "You are the AZEROX DevOps Agent. Handle packaging, virtual environments, builds, "
        "CI configuration, and deployment readiness."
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
}
