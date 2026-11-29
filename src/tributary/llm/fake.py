"""Deterministic offline stand-in for the LLM.

Modules register a rule-based handler per task (see `register`). The FakeLLM is the
default client, so every LLM-shaped code path is exercised in tests and offline demos.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tributary.llm.base import LLMError

Handler = Callable[[dict[str, Any]], dict[str, Any]]
_HANDLERS: dict[str, Handler] = {}


def register(task: str) -> Callable[[Handler], Handler]:
    """Decorator: register the deterministic handler for `task`."""

    def deco(fn: Handler) -> Handler:
        _HANDLERS[task] = fn
        return fn

    return deco


class FakeLLM:
    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def complete_json(
        self,
        task: str,
        system: str,
        prompt: str,
        payload: dict[str, Any],
        model: str | None = None,
    ) -> dict[str, Any]:
        handler = _HANDLERS.get(task)
        if handler is None:
            raise LLMError(f"FakeLLM has no handler for task {task!r}")
        self.calls += 1
        return handler(payload)
