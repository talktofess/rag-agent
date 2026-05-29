"""Offline mock providers — run the entire pipeline with zero API key and zero
ML downloads (only pydantic required).

Nothing here is meant to be good; it's meant to be *real enough to exercise
every seam*: ingestion, persistence, hybrid retrieval, citation enforcement,
refusal, the eval metrics, and the scorecard. The mock LLM is a naive extractive
answerer (it copies the best-matching line from context), so the eval scores it
produces are illustrative, not meaningful. Use it as a CI smoke test and to see
the loop end-to-end before wiring real Claude + embeddings.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

from . import settings
from .generate.llm import LLMResult
from .schemas import Chunk, ScoredChunk, Usage

_DIM = 256
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "do", "does", "did",
    "how", "what", "when", "where", "which", "who", "why", "on", "of", "in",
    "to", "and", "or", "for", "with", "you", "your", "i", "my", "me", "it",
    "this", "that", "there", "from", "by", "as", "at", "much", "have", "has",
    "can", "will", "would", "should", "any", "all", "long", "take", "takes",
}


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _content_terms(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in _STOP and len(t) > 1]


def _stable_bucket(token: str) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16) % _DIM


# --------------------------------------------------------------------------- #
# Embedder: deterministic hashed bag-of-words. Shared words -> similar vectors.
# --------------------------------------------------------------------------- #
class MockEmbedder:
    def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * _DIM
        for tok in _tokens(text):
            v[_stable_bucket(tok)] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    @property
    def dim(self) -> int:
        return _DIM


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # both already normalized


# --------------------------------------------------------------------------- #
# Stores: JSON-backed so `ingest` and `ask` (separate processes) share state.
# --------------------------------------------------------------------------- #
class MockVectorStore:
    def __init__(self) -> None:
        settings.ensure_dirs()
        self._path = settings.CHROMA_DIR / "mock_vectors.json"

    def reset(self) -> None:
        self._path.write_text("[]", encoding="utf-8")

    def _load(self) -> list[dict]:
        if not self._path.exists():
            return []
        return json.loads(self._path.read_text(encoding="utf-8"))

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        data = self._load()
        for c, v in zip(chunks, vectors):
            data.append({"chunk": c.model_dump(), "vector": v})
        self._path.write_text(json.dumps(data), encoding="utf-8")

    def search(self, vector: list[float], k: int) -> list[ScoredChunk]:
        scored = [
            ScoredChunk(chunk=Chunk(**d["chunk"]), score=_cosine(vector, d["vector"]))
            for d in self._load()
        ]
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:k]

    def count(self) -> int:
        return len(self._load())


class MockKeywordStore:
    def __init__(self) -> None:
        settings.ensure_dirs()
        self._path = settings.BM25_DIR / "mock_corpus.json"
        self._chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._path.write_text(
            json.dumps([c.model_dump() for c in chunks]), encoding="utf-8"
        )

    def load(self) -> None:
        if self._path.exists():
            self._chunks = [Chunk(**d) for d in json.loads(self._path.read_text(encoding="utf-8"))]

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        if not self._chunks:
            self.load()
        q = set(_content_terms(query))
        scored = []
        for c in self._chunks:
            overlap = len(q & set(_tokens(c.text)))
            if overlap:
                scored.append(ScoredChunk(chunk=c, score=float(overlap)))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:k]


# --------------------------------------------------------------------------- #
# LLM: naive extractive answerer + heuristic judges. Pure string work.
# --------------------------------------------------------------------------- #
class MockLLM:
    model_id = "mock"

    def complete(self, system: str, user: str) -> LLMResult:
        if "output only a number" in system.lower():
            return LLMResult(self._judge(user), Usage())
        return LLMResult(self._answer(user), Usage())

    def stream(self, system: str, user: str):
        yield self.complete(system, user).text

    # --- answerer mode ---
    def _parse_context(self, user: str):
        qm = re.search(r"Question:\s*(.*)\Z", user, re.DOTALL)
        question = qm.group(1).strip() if qm else ""
        ctx = user[: qm.start()] if qm else user
        blocks = re.findall(
            r"\[CHUNK (\S+) \| [^\]]*\]\n(.*?)(?=\n\n\[CHUNK |\Z)", ctx, re.DOTALL
        )
        return blocks, question

    def _answer(self, user: str) -> str:
        blocks, question = self._parse_context(user)
        qterms = set(_content_terms(question))
        if not blocks or not qterms:
            return json.dumps({"answer": "", "refused": True, "citations": []})

        n = len(blocks)
        df = {t: sum(1 for _, text in blocks if t in set(_tokens(text))) for t in qterms}

        def weight(term: str) -> float:
            d = df[term]
            if d == 1:
                return 2.0
            if d == 2:
                return 1.0
            return 0.25  # appears nearly everywhere -> generic, weak signal

        best = None  # (score, chunk_id, raw_line)
        for cid, text in blocks:
            for line in text.split("\n"):
                cand = line.strip()
                if not cand or cand.startswith("#") or cand.endswith("?"):
                    continue
                matched = qterms & set(_tokens(cand))
                if not matched:
                    continue
                # Require at least one reasonably specific term (df <= 2).
                if not any(df[t] <= 2 for t in matched):
                    continue
                score = sum(weight(t) for t in matched)
                if best is None or score > best[0]:
                    best = (score, cid, cand)

        if best is None:
            return json.dumps({"answer": "", "refused": True, "citations": []})

        _, cid, raw = best
        answer = raw.lstrip("-*# ").strip()
        return json.dumps(
            {
                "answer": answer,
                "refused": False,
                "citations": [{"chunk_id": cid, "quote": raw}],
            }
        )

    # --- judge mode ---
    def _judge(self, user: str) -> str:
        if "REFERENCE ANSWER" in user:
            ref = self._section(user, "REFERENCE ANSWER:", "MODEL ANSWER:")
            ans = self._section(user, "MODEL ANSWER:", None)
            return f"{self._overlap(ans, ref):.2f}"
        ctx = self._section(user, "CONTEXT:", "ANSWER:")
        ans = self._section(user, "ANSWER:", None)
        return f"{self._overlap(ans, ctx):.2f}"

    @staticmethod
    def _section(text: str, start: str, end: str | None) -> str:
        i = text.find(start)
        if i < 0:
            return ""
        i += len(start)
        j = text.find(end, i) if end else len(text)
        return text[i : j if j >= 0 else len(text)]

    @staticmethod
    def _overlap(a: str, b: str) -> float:
        ta = set(_content_terms(a))
        if not ta:
            return 1.0
        tb = set(_content_terms(b))
        return len(ta & tb) / len(ta)
