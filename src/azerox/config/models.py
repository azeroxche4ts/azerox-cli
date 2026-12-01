"""Pydantic configuration models and validated schemas for AZEROX."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


class ExecutionMode(StrEnum):
    """Human-in-the-loop autonomy modes."""

    PLAN = "plan"
    ASSISTED = "assisted"
    AUTONOMOUS = "autonomous"


class AgentRole(StrEnum):
    """The 10 specialized agent roles in AZEROX."""

    ORCHESTRATOR = "orchestrator"
    PLANNER = "planner"
    ENGINEER = "engineer"
    RESEARCHER = "researcher"
    REVIEWER = "reviewer"
    TESTER = "tester"
    DEBUGGER = "debugger"
    SECURITY = "security"
    DOCS = "docs"
    DEVOPS = "devops"
    ANALYZER = "analyzer"
    INPUT_UNDERSTANDING = "input_understanding"
    PROMPT_ENGINEER = "prompt_engineer"
    INTENT_CLASSIFIER = "intent_classifier"
    DATA = "data"
    SYSTEM = "system"
    DESIGN = "design"
    AGGREGATOR = "aggregator"
    VERIFIER = "verifier"
    RESPONSE = "response"
    MEMORY = "memory"


DEFAULT_AGENT_DESCRIPTIONS: dict[AgentRole, str] = {
    AgentRole.ORCHESTRATOR: "Decomposes goals, assigns tasks, coordinates execution, and synthesizes results.",
    AgentRole.PLANNER: "Creates implementation plans, milestones, acceptance criteria, and dependency graphs.",
    AgentRole.ENGINEER: "Writes and modifies source code using focused diffs.",
    AgentRole.RESEARCHER: "Examines documentation, APIs, libraries, and technical alternatives.",
    AgentRole.REVIEWER: "Reviews patches for correctness, maintainability, security, and architecture.",
    AgentRole.TESTER: "Creates tests, executes test suites, and reports failures.",
    AgentRole.DEBUGGER: "Analyzes tracebacks, failing tests, logs, and runtime errors.",
    AgentRole.SECURITY: "Checks dependencies, insecure patterns, secrets exposure, and risky commands.",
    AgentRole.DOCS: "Creates README files, setup instructions, architecture docs, and API docs.",
    AgentRole.DEVOPS: "Handles project setup, environments, builds, and deployment preparation.",
    AgentRole.ANALYZER: "Performs deep static, architectural, dependency, and data-flow analysis.",
    AgentRole.INPUT_UNDERSTANDING: "Cleans raw user input and extracts goals, constraints, context, and output format.",
    AgentRole.PROMPT_ENGINEER: "Optimizes raw commands into structured, detailed prompts without inventing requirements.",
    AgentRole.INTENT_CLASSIFIER: "Classifies task purpose, complexity, required tools, risks, and specialist roles.",
    AgentRole.DATA: "Handles data processing, schemas, queries, analytics, and structured transformations.",
    AgentRole.SYSTEM: "Handles OS/shell environment, processes, networking, and system diagnostics.",
    AgentRole.DESIGN: "Designs UI/UX, architecture diagrams, API contracts, and component structure.",
    AgentRole.AGGREGATOR: "Collects subtask outputs, resolves conflicts, and merges deliverables.",
    AgentRole.VERIFIER: "Independently validates correctness, tests, evidence, and requirement compliance.",
    AgentRole.RESPONSE: "Formats the final user-friendly answer, code, report, and limitations.",
    AgentRole.MEMORY: "Stores approved preferences, reusable knowledge, and task outcomes for future requests.",
}


class AgentConfig(BaseModel):
    """Per-agent configuration and optional model/provider override."""

    enabled: bool = True
    provider: str | None = None
    model: str | None = None
    max_tokens: int = Field(default=2048, ge=256, le=200_000)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    timeout_seconds: int = Field(default=600, ge=10, le=3600)


class ProviderConfig(BaseModel):
    """Non-secret configuration for a model provider."""

    enabled: bool = True
    base_url: str | None = None
    default_model: str | None = None
    timeout_seconds: int = Field(default=60, ge=5, le=600)
    max_retries: int = Field(default=2, ge=0, le=10)


class MCPServerConfig(BaseModel):
    """Configuration for an external MCP (Model Context Protocol) server."""

    enabled: bool = True
    command: str = ""
    args: list[str] = Field(default_factory=list)
    url: str | None = None
    env: dict[str, str] = Field(default_factory=dict)


def _default_agents() -> dict[str, AgentConfig]:
    return {role.value: AgentConfig() for role in AgentRole}


def _default_providers() -> dict[str, ProviderConfig]:
    return {
        "ollama": ProviderConfig(
            enabled=True,
            base_url="http://127.0.0.1:11434",
            default_model="qwen3:4b",
            timeout_seconds=120,
        ),
        "openai": ProviderConfig(
            enabled=True,
            base_url="https://api.openai.com/v1",
            default_model="gpt-4o-mini",
        ),
        "anthropic": ProviderConfig(
            enabled=True,
            base_url="https://api.anthropic.com",
            default_model="claude-3-5-sonnet-latest",
        ),
        "gemini": ProviderConfig(
            enabled=True,
            base_url="https://generativelanguage.googleapis.com/v1beta",
            default_model="gemini-2.5-flash",
        ),
        "openrouter": ProviderConfig(
            enabled=True,
            base_url="https://openrouter.ai/api/v1",
            default_model="openrouter/auto",
        ),
        "openai_compatible": ProviderConfig(
            enabled=False,
            base_url="http://127.0.0.1:8000/v1",
            default_model="local-model",
        ),
    }


class AzeroxConfig(BaseModel):
    """Root validated configuration for AZEROX (never stores raw API secrets)."""

    config_version: int = 3
    default_provider: str = "ollama"
    default_model: str = "qwen3:4b"
    fallback_provider: str | None = "ollama"
    fallback_model: str | None = "qwen3:4b"
    local_first: bool = True
    multi_provider_routing: bool = True
    theme: str = "crimson"
    disabled_skills: list[str] = Field(default_factory=list)
    execution_mode: ExecutionMode = ExecutionMode.ASSISTED
    max_parallel_agents: int = Field(default=3, ge=1, le=16)
    max_iterations: int = Field(default=8, ge=1, le=50)
    command_timeout_seconds: int = Field(default=120, ge=5, le=3600)
    max_output_bytes: int = Field(default=65536, ge=1024, le=1048576)
    token_budget: int = Field(default=0, ge=0, le=50_000_000)
    cost_budget_usd: float = Field(default=5.0, ge=0.0, le=1000.0)
    require_approval_for_mutations: bool = True
    low_memory_mode: bool = False
    auto_update: bool = True
    excluded_dirs: list[str] = Field(
        default_factory=lambda: [
            ".git",
            ".venv",
            "venv",
            "node_modules",
            "__pycache__",
            ".pytest_cache",
            "dist",
            "build",
        ]
    )
    agents: dict[str, AgentConfig] = Field(default_factory=_default_agents)
    providers: dict[str, ProviderConfig] = Field(default_factory=_default_providers)
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)

    @field_validator("default_provider")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("default_provider cannot be empty")
        return cleaned

    @field_validator("agents", mode="before")
    @classmethod
    def _ensure_all_agents(cls, value: Any) -> dict[str, Any]:
        merged = {role.value: AgentConfig().model_dump() for role in AgentRole}
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(v, AgentConfig):
                    merged[k] = v.model_dump()
                elif isinstance(v, dict):
                    merged[k] = {**merged.get(k, {}), **v}
        return merged

    def enabled_agents(self) -> list[str]:
        return [name for name, cfg in self.agents.items() if cfg.enabled]

    def export_safe_dict(self) -> dict[str, Any]:
        """Export configuration without any sensitive fields."""
        return self.model_dump(mode="json")


def default_config_dir() -> Path:
    return Path.home() / ".config" / "azerox"


def default_data_dir() -> Path:
    return Path.home() / ".local" / "share" / "azerox"
