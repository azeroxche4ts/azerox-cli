"""Routing policies for selecting models based on task, capability, and cost."""

from __future__ import annotations

from dataclasses import dataclass

from azerox.config.models import AgentRole


@dataclass(frozen=True)
class RoutingRequest:
    """Criteria used by the model router to choose a provider and model."""

    role: AgentRole | str = AgentRole.ENGINEER
    require_tools: bool = False
    require_vision: bool = False
    min_context_window: int = 4096
    prefer_local: bool | None = None
    prefer_low_cost: bool = False


@dataclass(frozen=True)
class RouteDecision:
    """Resolved provider, model, and fallback information."""

    provider_name: str
    model: str
    reason: str
    is_fallback: bool = False
