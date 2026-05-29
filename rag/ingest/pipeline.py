"""Offline ingestion: raw docs -> chunks -> dense + sparse indexes.

Both indexes are built from the same chunks at ingest time so query-time hybrid
is just a fusion step.
"""
from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..index.bm25_store import BM25Store
from ..index.chroma_store import ChromaStore
from ..retrieve.embedder import make_embedder
from .chunker import chunk_docs
from .loaders import load_dir


def ingest_dir(directory: str | Path, cfg: Config, reset: bool = True, mock: bool = False) -> int:
    docs = load_dir(directory)
    if not docs:
        raise SystemExit(f"No supported documents found in {directory}")

    chunks = chunk_docs(docs, cfg)
    if not chunks:
        raise SystemExit("Documents produced zero chunks — check loaders/chunk_size.")

    if mock:
        from ..mock import MockEmbedder, MockKeywordStore, MockVectorStore

        embedder, vs, bm = MockEmbedder(), MockVectorStore(), MockKeywordStore()
    else:
        embedder = make_embedder(cfg.embed_model)
        vs, bm = ChromaStore(), BM25Store()

    vectors = embedder.embed([c.text for c in chunks], is_query=False)
    if reset:
        vs.reset()
    vs.upsert(chunks, vectors)
    bm.build(chunks)

    return len(chunks)
