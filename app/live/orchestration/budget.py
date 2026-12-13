"""One request, one ledger. No await between a limit check and its reservation."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from app.live.contracts import Usage


@dataclass(frozen=True)
class BudgetLimits:
    timeout_seconds: float = 30
    max_tasks: int = 3
    concurrency: int = 2
    models: int = 8
    tools: int = 6
    tokens: int = 16384
    final_tokens: int = 512
    model_context_tokens: int | None = None

    def __post_init__(self) -> None:
        if min(self.max_tasks, self.concurrency, self.timeout_seconds) <= 0:
            raise ValueError("expected positive task limits and deadline")
        if min(self.tools, self.models, self.tokens, self.final_tokens) < 0:
            raise ValueError("negative budget")
        if self.model_context_tokens is not None and self.model_context_tokens <= 0:
            raise ValueError("expected positive model context limit")


class SharedBudget:
    """Single event-loop owner. Tickets are settled even when a call is cancelled."""

    def __init__(self, limits: BudgetLimits, clock: Callable[[], float] = time.monotonic):
        self.limits = limits
        self.clock = clock
        self.started = clock()
        self._models = self._tools = self._tokens = 0
        self._estimated = False
        self._physical: int | None = 0
        self._pending: dict[int, tuple[str, int]] = {}

    def remaining_seconds(self) -> float:
        return max(0, self.limits.timeout_seconds - (self.clock() - self.started))

    def _remaining_tokens(self, *, final: bool) -> int:
        reserved = 0 if final else self.limits.final_tokens
        return self.limits.tokens - self._tokens - reserved

    def model_tokens_available(self, *, final: bool = False) -> int:
        remaining = self._remaining_tokens(final=final)
        limit = self.limits.model_context_tokens
        return remaining if limit is None else min(remaining, limit)

    async def reserve(
        self, kind: Literal["model", "tool"], tokens: int = 0, *, final: bool = False
    ) -> int | None:
        if tokens < 0 or not self.remaining_seconds():
            return None
        reserve_final = not final and self.limits.final_tokens > 0
        available = (
            self.model_tokens_available(final=final)
            if kind == "model"
            else self._remaining_tokens(final=final)
        )
        if tokens > available:
            return None
        if kind == "model":
            if self._models >= self.limits.models - int(reserve_final):
                return None
            self._models += 1
        else:
            if self._tools >= self.limits.tools:
                return None
            self._tools += 1
        ticket = self._tools + self._models
        self._pending[ticket] = kind, tokens
        self._tokens += tokens
        return ticket

    async def settle(
        self, ticket: int, *, tokens: int | None = None, physical_calls: int | None = None
    ) -> None:
        kind, estimate = self._pending.pop(ticket)
        if tokens is not None and tokens >= 0:
            self._tokens += tokens - estimate
        elif kind == "model" or estimate:
            self._estimated = True
        if kind == "model" and self._physical is not None:
            self._physical = None if physical_calls is None else self._physical + physical_calls

    def usage(self) -> Usage:
        return Usage(
            tool_calls=self._tools,
            model_calls=self._models,
            tokens=self._tokens,
            estimated=self._estimated or bool(self._pending),
            physical_calls=self._physical if self._models else None,
        )
