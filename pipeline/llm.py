"""LLM interface for the report writer. The writer depends only on `LLMClient`, so tests use
`FakeLLM` and never touch the network."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from pipeline import config


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None
    latency_s: float = 0.0
    request_id: str | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> LLMResponse: ...


class LLMConfigError(RuntimeError):
    pass


class AnthropicLLM:
    """Messages API call. The key comes from ANTHROPIC_API_KEY only (never a file, never logged).
    Token counts come from the response's `usage`; latency is the client-side wall time of the
    request (the API reports none). Opus 5.5 takes no sampling parameters and Sonnet 5.5 rejects
    non-default ones, so none are sent; only effort is set. The SDK
    already retries transient HTTP errors (max_retries=2), so there is no retry loop here."""

    def __init__(self, model: str | None = None, effort: str | None = None):
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMConfigError("ANTHROPIC_API_KEY is not set in the environment")
        import anthropic

        self._client = anthropic.Anthropic(api_key=key)
        self.model = model or config.REPORT_MODEL
        self.effort = effort or config.REPORT_EFFORT

    def complete(self, system: str, user: str) -> LLMResponse:
        t0 = time.perf_counter()
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=config.REPORT_MAX_TOKENS,
            system=system,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in msg.content if b.type == "text")
        return LLMResponse(
            text=text,
            model=msg.model,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            stop_reason=msg.stop_reason,
            latency_s=round(time.perf_counter() - t0, 3),
            request_id=getattr(msg, "_request_id", None),
            cache_read_input_tokens=getattr(msg.usage, "cache_read_input_tokens", None),
            cache_creation_input_tokens=getattr(msg.usage, "cache_creation_input_tokens", None),
        )


class FakeLLM:
    """Scripted responses, consumed in order. An item is a string or a callable (system, user) ->
    string. Records every call. Raises if the script runs out (a test asking for more calls than
    it scripted is a bug, not something to paper over)."""

    model = "fake-llm"

    def __init__(self, responses: list[str | Callable[[str, str], str]]):
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> LLMResponse:
        self.calls.append((system, user))
        if not self._responses:
            raise AssertionError("FakeLLM script exhausted")
        item = self._responses.pop(0)
        text = item(system, user) if callable(item) else item
        return LLMResponse(text=text, model=self.model, stop_reason="end_turn")
