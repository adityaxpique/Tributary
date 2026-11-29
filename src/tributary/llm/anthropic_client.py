"""Claude-backed LLM client (optional extra: `uv sync --extra llm`)."""

from __future__ import annotations

import os
from typing import Any

from tributary.llm.base import LLMError, extract_json
from tributary.llm.cache import ResponseCache

DEFAULT_MODEL = "claude-sonnet-5-5"  # model + mapping proposals
ADJUDICATION_MODEL = "claude-haiku-5-5"  # cheap pairwise adjudication
_FALLBACK_CAPABLE = ("claude-sonnet-5-5", "claude-opus-5-5")


class AnthropicClient:
    name = "anthropic"

    def __init__(
        self,
        default_model: str = DEFAULT_MODEL,
        cache: ResponseCache | None = None,
        max_calls: int | None = None,
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise LLMError("install the [llm] extra: uv sync --extra llm") from exc
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()
        self.default_model = default_model
        self.cache = cache if cache is not None else ResponseCache()
        self.max_calls = max_calls
        self.calls = 0  # real (uncached) API calls
        self.cache_hits = 0

    def _create(self, model: str, system: str, prompt: str) -> Any:
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        if model in _FALLBACK_CAPABLE:
            # Server-side refusal fallback: a declined request is re-run on a fallback model.
            return self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        return self._client.messages.create(**kwargs)

    def complete_json(
        self,
        task: str,
        system: str,
        prompt: str,
        payload: dict[str, Any],
        model: str | None = None,
    ) -> dict[str, Any]:
        model = model or self.default_model
        key = ResponseCache.make_key(model, task, system, prompt)
        cached = self.cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise LLMError("LLM call budget exhausted")
        self.calls += 1
        try:
            response = self._create(model, system, prompt)
        except self._anthropic.APIStatusError as exc:
            raise LLMError(f"API error {exc.status_code}: {exc.message}") from exc
        except self._anthropic.APIConnectionError as exc:
            raise LLMError(f"connection error: {exc}") from exc
        if response.stop_reason == "refusal":
            raise LLMError("model declined the request")
        text = "".join(b.text for b in response.content if b.type == "text")
        data = extract_json(text)
        self.cache.put(key, model, task, data)
        return data


def has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
