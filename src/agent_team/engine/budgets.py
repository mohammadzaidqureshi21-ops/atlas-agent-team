"""Step, token, tool-call, and wall-clock execution budget guardrails."""

from __future__ import annotations

import time
from typing import Any


class BudgetExceededError(RuntimeError):
    """Raised when an execution run hits a configured resource guardrail."""

    def __init__(self, dimension: str, used: float, limit: float) -> None:
        super().__init__(f"Budget exceeded on '{dimension}': used {used} > limit {limit}.")
        self.dimension = dimension
        self.used = used
        self.limit = limit


class BudgetTracker:
    """Tracks resource consumption across a mission run and fails cleanly at limits."""

    def __init__(
        self,
        *,
        max_steps: int = 20,
        max_tokens: int = 50_000,
        max_tool_calls: int = 50,
        max_seconds: float = 120.0,
    ) -> None:
        self.max_steps = max(1, int(max_steps))
        self.max_tokens = max(1, int(max_tokens))
        self.max_tool_calls = max(1, int(max_tool_calls))
        self.max_seconds = max(0.1, float(max_seconds))
        self.steps_used = 0
        self.tokens_used = 0
        self.tool_calls_used = 0
        self._started = time.monotonic()

    @property
    def elapsed_seconds(self) -> float:
        return round(max(0.0, time.monotonic() - self._started), 3)

    def check_time(self) -> None:
        elapsed = time.monotonic() - self._started
        if elapsed > self.max_seconds:
            raise BudgetExceededError("max_seconds", round(elapsed, 3), self.max_seconds)

    def consume(
        self,
        *,
        steps: int = 0,
        tokens: int = 0,
        tool_calls: int = 0,
    ) -> None:
        self.check_time()
        self.steps_used += max(0, int(steps))
        self.tokens_used += max(0, int(tokens))
        self.tool_calls_used += max(0, int(tool_calls))
        if self.steps_used > self.max_steps:
            raise BudgetExceededError("max_steps", self.steps_used, self.max_steps)
        if self.tokens_used > self.max_tokens:
            raise BudgetExceededError("max_tokens", self.tokens_used, self.max_tokens)
        if self.tool_calls_used > self.max_tool_calls:
            raise BudgetExceededError("max_tool_calls", self.tool_calls_used, self.max_tool_calls)

    def snapshot(self) -> dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "steps_used": self.steps_used,
            "max_tokens": self.max_tokens,
            "tokens_used": self.tokens_used,
            "max_tool_calls": self.max_tool_calls,
            "tool_calls_used": self.tool_calls_used,
            "max_seconds": self.max_seconds,
            "elapsed_seconds": self.elapsed_seconds,
        }


__all__ = ["BudgetExceededError", "BudgetTracker"]
