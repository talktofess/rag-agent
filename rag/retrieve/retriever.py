"""The retrieval pipeline: dense (+ optional sparse fusion) (+ optional rerank).

Every stage is gated by Config so the eval harness can toggle hybrid/rerank and
measure the lift. This is the object Layer 4 experiments mutate.
"""
from __future__ import annotations

from ..config import Config
from ..index.base import KeywordStore, VectorStore
from ..schemas import ScoredChunk
from .embedder import Embedder
from .fusion import reciprocal_rank_fusion
from .reranker import make_reranker


class Retriever:
    def __init__(
        self,
        cfg: Config,
        embedder: Embedder,
        vector_store: VectorStore,
        keyword_store: KeywordStore,
        mock: bool = False,
    ) -> None:
        self.cfg = cfg
        self.embedder = embedder
        self.vs = vector_store
        self.kw = keyword_store
        self.mock = mock  # mock skips the cross-encoder (an ML dependency)

    def retrieve(self, query: str) -> list[ScoredChunk]:
        cfg = self.cfg

        qvec = self.embedder.embed([query], is_query=True)[0]
        dense = self.vs.search(qvec, cfg.k)

        if cfg.use_hybrid:
            sparse = self.kw.search(query, cfg.k)
            candidates = reciprocal_rank_fusion([dense, sparse])
        else:
            candidates = dense

        if cfg.use_reranker and not self.mock:
            reranker = make_reranker(cfg.reranker_model)
            return reranker.rerank(query, candidates, cfg.final_n)

        return candidates[: cfg.final_n]
