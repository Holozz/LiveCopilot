"""Asynchronous request ports. Implementations are injected by the runtime."""

from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import Literal, Protocol

from .core import AccessScope, LiveContext, LiveRequest, Target
from .tasks import (
    Capability,
    LiveResult,
    Stage,
    StageStatus,
    TaskInput,
    TaskResult,
    TaskSpec,
    Usage,
)


class ContextProvider(Protocol):
    async def resolve(
        self, principal_id: str | None, request: LiveRequest, as_of: datetime, *, trace_id: str
    ) -> LiveContext | LiveResult: ...

    async def recheck(self, scope: AccessScope, targets: tuple[Target, ...]) -> bool: ...


class Budget(Protocol):
    def remaining_seconds(self) -> float: ...

    def model_tokens_available(self, *, final: bool = False) -> int: ...

    async def reserve(
        self, kind: Literal["model", "tool"], tokens: int = 0, *, final: bool = False
    ) -> int | None:
        """Atomically charge a call and estimated tokens. None denies the call."""
        ...

    async def settle(
        self, ticket: int, *, tokens: int | None = None, physical_calls: int | None = None
    ) -> None: ...

    def usage(self) -> Usage: ...


Handler = Callable[[TaskSpec, LiveContext, tuple[TaskInput, ...], Budget], Awaitable[TaskResult]]
Progress = Callable[[Stage, StageStatus], Awaitable[None]]


class Graph(Protocol):
    async def run(
        self,
        context: LiveContext,
        request: LiveRequest,
        handlers: Mapping[Capability, Handler],
        progress: Progress | None = None,
    ) -> LiveResult: ...
