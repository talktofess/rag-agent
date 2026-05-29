"""Cheap, no-LLM metrics. These gate every commit in CI because they cost
nothing to run.
"""
from __future__ import annotations

from ..schemas import LabeledQ, ScoredChunk


def retrieval_hit(q: LabeledQ, retrieved: list[ScoredChunk]) -> float:
    """1.0 if any expected source appears among the retrieved chunks' sources."""
    if not q.expected_sources:
        return 0.0
    got = {sc.chunk.source for sc in retrieved}
    return 1.0 if any(src in got for src in q.expected_sources) else 0.0


def refusal_correct(q: LabeledQ, refused: bool) -> float:
    """For out-of-corpus questions, refusing is correct; for in-corpus, answering is."""
    return 1.0 if (q.out_of_corpus == refused) else 0.0
