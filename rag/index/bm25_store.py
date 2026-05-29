"""Sparse keyword store (BM25). Persists its tokenized corpus to disk so the
query path can reload it without re-ingesting.
"""
from __future__ import annotations

import json
import re

from ..schemas import Chunk, ScoredChunk
from .. import settings

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Store:
    def __init__(self) -> None:
        self._bm25 = None
        self._chunks: list[Chunk] = []
        self._path = settings.BM25_DIR / "corpus.json"

    def build(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi

        settings.ensure_dirs()
        self._chunks = chunks
        tokenized = [_tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized)
        self._path.write_text(
            json.dumps([c.model_dump() for c in chunks]), encoding="utf-8"
        )

    def load(self) -> None:
        from rank_bm25 import BM25Okapi

        if not self._path.exists():
            self._chunks, self._bm25 = [], None
            return
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        self._chunks = [Chunk(**r) for r in raw]
        self._bm25 = BM25Okapi([_tokenize(c.text) for c in self._chunks])

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        if self._bm25 is None:
            self.load()
        if self._bm25 is None or not self._chunks:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self._chunks, scores), key=lambda x: x[1], reverse=True)[:k]
        return [ScoredChunk(chunk=c, score=float(s)) for c, s in ranked]
