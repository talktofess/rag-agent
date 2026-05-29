"""Dense vector store backed by a local, persistent Chroma collection.

We pass our OWN embeddings (Chroma's default embedder is bypassed) so the
embedding model stays a Config knob the eval harness controls.
"""
from __future__ import annotations

from ..schemas import Chunk, ScoredChunk
from .. import settings


def _to_metadata(c: Chunk) -> dict:
    md = {
        "doc_id": c.doc_id,
        "source": c.source,
        "char_start": c.char_start,
        "char_end": c.char_end,
    }
    if c.page is not None:
        md["page"] = c.page
    if c.section is not None:
        md["section"] = c.section
    return md


def _from_record(cid: str, text: str, md: dict) -> Chunk:
    return Chunk(
        id=cid,
        doc_id=md.get("doc_id", ""),
        text=text,
        source=md.get("source", ""),
        page=md.get("page"),
        section=md.get("section"),
        char_start=md.get("char_start", 0),
        char_end=md.get("char_end", 0),
    )


class ChromaStore:
    def __init__(self, collection: str | None = None) -> None:
        import chromadb

        settings.ensure_dirs()
        self._client = chromadb.PersistentClient(path=str(settings.CHROMA_DIR))
        self._name = collection or settings.COLLECTION
        self._coll = self._client.get_or_create_collection(
            name=self._name, metadata={"hnsw:space": "cosine"}
        )

    def reset(self) -> None:
        try:
            self._client.delete_collection(self._name)
        except Exception:
            pass
        self._coll = self._client.get_or_create_collection(
            name=self._name, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        self._coll.upsert(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[_to_metadata(c) for c in chunks],
        )

    def search(self, vector: list[float], k: int) -> list[ScoredChunk]:
        res = self._coll.query(
            query_embeddings=[vector],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        out: list[ScoredChunk] = []
        for cid, text, md, dist in zip(ids, docs, metas, dists):
            out.append(ScoredChunk(chunk=_from_record(cid, text, md), score=1.0 - dist))
        return out

    def count(self) -> int:
        return self._coll.count()
