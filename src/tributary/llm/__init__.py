from tributary.llm.base import LLMClient, LLMError, extract_json
from tributary.llm.fake import FakeLLM, register


def get_client(kind: str = "fake", max_calls: int | None = None) -> LLMClient:
    """Return an LLM client: "fake" (default, offline) or "anthropic"."""
    if kind == "anthropic":
        from tributary.llm.anthropic_client import AnthropicClient

        return AnthropicClient(max_calls=max_calls)
    return FakeLLM()


__all__ = ["FakeLLM", "LLMClient", "LLMError", "extract_json", "get_client", "register"]
