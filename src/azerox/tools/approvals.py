"""Human-in-the-loop approval manager for Plan, Assisted, and Autonomous modes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from azerox.config.models import ExecutionMode
from azerox.security.permissions import RiskLevel


@dataclass
class ApprovalRequest:
    """Describes an action awaiting human approval."""

    action: str
    target: str
    risk: RiskLevel
    details: str = ""


ApprovalCallback = Callable[[ApprovalRequest], bool]


class ApprovalManager:
    """Enforces mode-based mutation and high-risk command gates."""

    def __init__(
        self,
        mode: ExecutionMode = ExecutionMode.ASSISTED,
        require_approval_for_mutations: bool = True,
        callback: ApprovalCallback | None = None,
    ) -> None:
        self.mode = mode
        self.require_approval_for_mutations = require_approval_for_mutations
        self.callback = callback
        self.pending: list[ApprovalRequest] = []

    def check(self, request: ApprovalRequest) -> tuple[bool, str]:
        """Return (approved, reason)."""
        if self.mode == ExecutionMode.PLAN:
            return False, f"Blocked in PLAN mode: {request.action} on {request.target}"

        if request.risk == RiskLevel.CRITICAL:
            if self.callback is not None:
                ok = self.callback(request)
                return ok, "User confirmed critical action" if ok else "User rejected critical action"
            self.pending.append(request)
            return False, f"Critical action requires explicit confirmation: {request.details or request.target}"

        if self.mode in (ExecutionMode.AUTONOMOUS, ExecutionMode.AUTO):
            if request.risk == RiskLevel.HIGH and self.callback is not None:
                ok = self.callback(request)
                return ok, "User confirmed high-risk action" if ok else "User rejected high-risk action"
            return True, f"Approved in {self.mode.value} mode"

        # ASSISTED mode
        if request.risk in (RiskLevel.MEDIUM, RiskLevel.HIGH) and self.require_approval_for_mutations:
            if self.callback is not None:
                ok = self.callback(request)
                return ok, "Approved by user" if ok else "Rejected by user"
            self.pending.append(request)
            return False, f"Awaiting approval in ASSISTED mode: {request.action} ({request.target})"

        return True, "Low-risk action approved"
