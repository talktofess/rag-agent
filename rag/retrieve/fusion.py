"""Reciprocal Rank Fusion — parameter-free, robust hybrid merge.

Combines several ranked lists by summing 1/(k + rank) across them. The standard
strong baseline for dense+sparse hybrid retrieval.
"""
from __future__ import annotations

from collections import defaultdict

from ..schemas import ScoredChunk


def reciprocal_rank_fusion(
    rankings: list[list[ScoredChunk]], k: int = 60
) -> list[ScoredChunk]:
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, ScoredChunk] = {}
    for ranking in rankings:
        for rank, sc in enumerate(ranking):
            scores[sc.chunk.id] += 1.0 / (k + rank)
            by_id.setdefault(sc.chunk.id, sc)
    fused = [
        ScoredChunk(chunk=by_id[cid].chunk, score=score)
        for cid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ]
    return fused
