"""Multi-agent orchestration and specialized agent roles."""

from azerox.agents.base import ActivityCallback, AgentResult, BaseAgent
from azerox.agents.catalog import (
    AGENT_CATALOG,
    AgentProfile,
    CatalogAgent,
    resolve_agent_profile,
    search_agent_catalog,
)
from azerox.agents.orchestrator import MultiAgentOrchestrator, OrchestrationReport
from azerox.agents.roles import ROLE_AGENT_CLASSES

__all__ = [
    "AGENT_CATALOG",
    "ActivityCallback",
    "AgentProfile",
    "AgentResult",
    "BaseAgent",
    "CatalogAgent",
    "MultiAgentOrchestrator",
    "OrchestrationReport",
    "ROLE_AGENT_CLASSES",
    "resolve_agent_profile",
    "search_agent_catalog",
]
