"""LLM abstraction.

Every LLM call in Tributary is a *task* (e.g. "propose_model", "suggest_mapping",
"adjudicate") with a structured JSON payload in and a JSON object out. The real client
renders `system` + `prompt` for Claude; the FakeLLM ignores the prose and dispatches the
payload to a deterministic, rule-based handler for that task. This keeps the whole
pipeline runnable (and testable) with no API key.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, runtime_checkable


class LLMError(RuntimeError):
    """Raised when an LLM call fails or returns unusable output."""


@runtime_checkable
class LLMClient(Protocol):
    name: str
    calls: int

    def complete_json(
        self,
        task: str,
        system: str,
        prompt: str,
        payload: dict[str, Any],
        model: str | None = None,
    ) -> dict[str, Any]: ...


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model response (tolerates code fences)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("no JSON object in response")
        candidate = text[start : end + 1]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMError(f"invalid JSON in response: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("response JSON is not an object")
    return data
