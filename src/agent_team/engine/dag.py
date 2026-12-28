"""Mission DAG data structures, cycle detection, topological batching, and critical path."""

from __future__ import annotations

from collections import deque

from pydantic import BaseModel, ConfigDict, Field

from agent_team.schemas import AgentId, RiskTier


class DAGCycleError(ValueError):
    """Raised when a mission DAG contains a dependency cycle or missing dependency."""


class TaskNode(BaseModel):
    """Immutable node inside a planned mission DAG."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    agent_id: AgentId
    depends_on: tuple[str, ...] = ()
    risk_tier: RiskTier = "analyze"
    expected_tools: tuple[str, ...] = ()
    estimated_cost: int = Field(default=1, ge=1)


class MissionDAG(BaseModel):
    """Validated directed acyclic graph of specialist tasks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    nodes: tuple[TaskNode, ...]

    def node_map(self) -> dict[str, TaskNode]:
        return {node.task_id: node for node in self.nodes}


def toposort_batches(dag: MissionDAG) -> list[list[TaskNode]]:
    """Return parallelizable execution batches in topological order; raise on cycles."""
    by_id = dag.node_map()
    if len(by_id) != len(dag.nodes):
        raise DAGCycleError("Duplicate task_id detected in MissionDAG.")

    indegree: dict[str, int] = {node.task_id: 0 for node in dag.nodes}
    dependents: dict[str, list[str]] = {node.task_id: [] for node in dag.nodes}

    for node in dag.nodes:
        for dep in node.depends_on:
            if dep == node.task_id:
                raise DAGCycleError(f"Task '{node.task_id}' depends on itself.")
            if dep not in by_id:
                raise DAGCycleError(f"Task '{node.task_id}' depends on unknown task '{dep}'.")
            indegree[node.task_id] += 1
            dependents[dep].append(node.task_id)

    ready = deque(sorted(tid for tid, deg in indegree.items() if deg == 0))
    batches: list[list[TaskNode]] = []
    visited = 0

    while ready:
        batch_ids = sorted(ready)
        ready.clear()
        batches.append([by_id[tid] for tid in batch_ids])
        visited += len(batch_ids)
        next_ready: list[str] = []
        for tid in batch_ids:
            for nxt in dependents[tid]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    next_ready.append(nxt)
        ready.extend(sorted(next_ready))

    if visited != len(dag.nodes):
        remaining = sorted(tid for tid, deg in indegree.items() if deg > 0)
        raise DAGCycleError(f"Cycle detected in MissionDAG involving tasks: {remaining}.")
    return batches


def compute_critical_path(dag: MissionDAG) -> list[str]:
    """Compute the longest weighted dependency chain (task IDs) in the DAG."""
    batches = toposort_batches(dag)
    if not batches:
        return []
    dist: dict[str, int] = {}
    prev: dict[str, str | None] = {}
    for batch in batches:
        for node in batch:
            best_dep: str | None = None
            best_score = 0
            for dep in node.depends_on:
                if dist[dep] > best_score:
                    best_score = dist[dep]
                    best_dep = dep
            dist[node.task_id] = best_score + node.estimated_cost
            prev[node.task_id] = best_dep

    end_node = max(dist, key=lambda tid: (dist[tid], tid))
    path: list[str] = []
    cursor: str | None = end_node
    while cursor is not None:
        path.append(cursor)
        cursor = prev[cursor]
    path.reverse()
    return path


__all__ = [
    "DAGCycleError",
    "MissionDAG",
    "TaskNode",
    "compute_critical_path",
    "toposort_batches",
]
