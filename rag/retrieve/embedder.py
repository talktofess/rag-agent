"""Embedder protocol + local sentence-transformers implementation.

BGE models want an instruction prefix on *queries* (not documents) for best
retrieval, so embed() distinguishes the two via is_query.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Protocol

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]: ...
    @property
    def dim(self) -> int: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._name = model_name
        self._model = SentenceTransformer(model_name)
        self._is_bge = "bge" in model_name.lower()

    def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        if is_query and self._is_bge:
            texts = [_BGE_QUERY_PREFIX + t for t in texts]
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vecs.tolist()

    @property
    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())


@lru_cache(maxsize=4)
def make_embedder(model_name: str) -> SentenceTransformerEmbedder:
    """Cached so repeated experiments don't reload the same model."""
    return SentenceTransformerEmbedder(model_name)
