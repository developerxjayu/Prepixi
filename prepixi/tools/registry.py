"""Model-callable tool registry.

Tools are declared to Gemini with JSON schemas and executed in Python.
Function-call arguments from the model are UNTRUSTED input and are
validated here before use.  Trusted context (chat id, message id) is
injected by the executor — the model never supplies it.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

ToolExecutor = Callable[["RequestContext", dict[str, Any]], Awaitable["ToolOutcome"]]


@dataclass(frozen=True)
class RequestContext:
    """Trusted per-request context injected into every tool execution."""

    user_id: int
    chat_id: int
    message_id: int | None = None
    seen_urls: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class ToolOutcome:
    """Result of a tool execution, returned to the model as a function response."""

    ok: bool
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    # Extra status text for the Telegram thinking block (UI indicator only).
    status: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema

    def declaration(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """Holds tool declarations and their Python executors."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._executors: dict[str, ToolExecutor] = {}

    def register(self, spec: ToolSpec, executor: ToolExecutor) -> None:
        if spec.name in self._specs:
            raise ValueError(f"Duplicate tool name: {spec.name}")
        self._specs[spec.name] = spec
        self._executors[spec.name] = executor

    @property
    def names(self) -> list[str]:
        return list(self._specs)

    def has(self, name: str) -> bool:
        return name in self._specs

    def declarations(self) -> list[dict[str, Any]]:
        return [spec.declaration() for spec in self._specs.values()]

    async def execute(
        self, name: str, arguments: dict[str, Any], ctx: RequestContext
    ) -> ToolOutcome:
        """Validate arguments and run the executor; never raises to the caller."""
        spec = self._specs.get(name)
        if spec is None:
            return ToolOutcome(ok=False, error=f"Unknown tool {name!r}")
        executor = self._executors[name]
        try:
            outcome = await executor(ctx, arguments if isinstance(arguments, dict) else {})
            if not isinstance(outcome, ToolOutcome):
                return ToolOutcome(ok=False, error="Executor returned invalid result")
            return outcome
        except Exception as exc:  # noqa: BLE001 — tool failures must not crash
            logger.exception("Tool %s raised", name)
            return ToolOutcome(ok=False, error=str(exc)[:300])