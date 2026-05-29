"""Cross-encoder reranker. The biggest quality lever after hybrid retrieval —
re-scores (query, chunk) pairs jointly instead of comparing pooled vectors.
"""
from __future__ import annotations

from functools import lru_cache

from ..schemas import ScoredChunk


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self._model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:top_n]
        return [ScoredChunk(chunk=c.chunk, score=float(s)) for c, s in ranked]


@lru_cache(maxsize=2)
def make_reranker(model_name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name)
