"""Dependency-aware DAG task scheduler with bounded parallelism and budgets."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskNode:
    """A single unit of work assigned to an agent role."""

    id: str
    role: str
    title: str
    description: str
    dependencies: list[str] = field(default_factory=list)
    owned_paths: list[str] = field(default_factory=list)
    priority: int = 1
    max_retries: int = 1
    retries: int = 0
    status: TaskStatus = TaskStatus.PENDING
    result: str = ""
    error: str = ""


class TaskGraph:
    """DAG of TaskNodes with cycle detection and readiness queries."""

    def __init__(self, nodes: list[TaskNode]) -> None:
        self.nodes: dict[str, TaskNode] = {n.id: n for n in nodes}
        self._validate_no_cycles()

    def _validate_no_cycles(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(nid: str) -> None:
            if nid in visited:
                return
            if nid in visiting:
                raise ValueError(f"Dependency cycle detected at task '{nid}'")
            visiting.add(nid)
            node = self.nodes.get(nid)
            if node:
                for dep in node.dependencies:
                    if dep in self.nodes:
                        dfs(dep)
            visiting.remove(nid)
            visited.add(nid)

        for nid in self.nodes:
            dfs(nid)

    def ready_nodes(self) -> list[TaskNode]:
        ready: list[TaskNode] = []
        for node in self.nodes.values():
            if node.status != TaskStatus.PENDING:
                continue
            deps_done = all(
                (dep not in self.nodes) or (self.nodes[dep].status == TaskStatus.DONE)
                for dep in node.dependencies
            )
            if deps_done:
                ready.append(node)
        return sorted(ready, key=lambda n: n.priority)

    def has_pending(self) -> bool:
        return any(n.status in (TaskStatus.PENDING, TaskStatus.RUNNING) for n in self.nodes.values())


NodeExecutor = Callable[[TaskNode, dict[str, str]], Awaitable[str]]


class TaskScheduler:
    """Executes a TaskGraph respecting dependencies, concurrency limits, and retries."""

    def __init__(self, max_parallel: int = 3, sequential: bool = False) -> None:
        self.max_parallel = 1 if sequential else max(1, max_parallel)

    async def run(self, graph: TaskGraph, executor: NodeExecutor) -> TaskGraph:
        sem = asyncio.Semaphore(self.max_parallel)

        async def run_one(node: TaskNode) -> None:
            async with sem:
                node.status = TaskStatus.RUNNING
                dep_outputs = {
                    dep: graph.nodes[dep].result
                    for dep in node.dependencies
                    if dep in graph.nodes
                }
                while True:
                    try:
                        node.result = await executor(node, dep_outputs)
                        node.status = TaskStatus.DONE
                        return
                    except Exception as exc:
                        node.error = str(exc)
                        if node.retries < node.max_retries:
                            node.retries += 1
                            continue
                        node.status = TaskStatus.FAILED
                        return

        while True:
            ready = graph.ready_nodes()
            if not ready:
                break
            await asyncio.gather(*(run_one(n) for n in ready))
            # If any dependency failed, mark blocked downstream tasks cancelled
            for node in graph.nodes.values():
                if node.status == TaskStatus.PENDING and any(
                    dep in graph.nodes and graph.nodes[dep].status in (TaskStatus.FAILED, TaskStatus.CANCELLED)
                    for dep in node.dependencies
                ):
                    node.status = TaskStatus.CANCELLED
                    node.error = "Upstream dependency failed"

        return graph
