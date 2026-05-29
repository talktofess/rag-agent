"""LLM protocol + hosted Claude implementation.

The system prompt is sent as a cache-controlled block: it's stable across every
query, so prompt caching cuts cost and latency on repeated calls (the per-query
context goes in the user turn, which is not cached).
"""
from __future__ import annotations

import time
from typing import Iterator, Protocol

from ..schemas import Usage

# Approx USD per 1M tokens (input, output). Update as pricing changes.
_PRICES = {
    "claude-opus-4-8": (15.0, 75.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5-20251001": (0.80, 4.0),
}


def _cost(model: str, in_tok: int, out_tok: int) -> float:
    pin, pout = _PRICES.get(model, (3.0, 15.0))
    return (in_tok / 1_000_000) * pin + (out_tok / 1_000_000) * pout


class LLMResult:
    def __init__(self, text: str, usage: Usage) -> None:
        self.text = text
        self.usage = usage


class LLM(Protocol):
    model_id: str
    def complete(self, system: str, user: str) -> LLMResult: ...
    def stream(self, system: str, user: str) -> Iterator[str]: ...


class AnthropicLLM:
    def __init__(self, model: str, max_tokens: int = 1024, temperature: float = 0.0) -> None:
        from anthropic import Anthropic

        self.model_id = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._client = Anthropic()  # reads ANTHROPIC_API_KEY from env

    def _system_block(self, system: str) -> list[dict]:
        return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]

    def complete(self, system: str, user: str) -> LLMResult:
        t0 = time.perf_counter()
        resp = self._client.messages.create(
            model=self.model_id,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            system=self._system_block(system),
            messages=[{"role": "user", "content": user}],
        )
        dt = (time.perf_counter() - t0) * 1000
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        usage = Usage(
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=dt,
            cost_usd=_cost(self.model_id, resp.usage.input_tokens, resp.usage.output_tokens),
        )
        return LLMResult(text=text, usage=usage)

    def stream(self, system: str, user: str) -> Iterator[str]:
        with self._client.messages.stream(
            model=self.model_id,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            system=self._system_block(system),
            messages=[{"role": "user", "content": user}],
        ) as stream:
            for delta in stream.text_stream:
                yield delta
