"""Data contracts shared across the system.

The metadata on `Chunk` (source/page/section/char_span) is load-bearing: it is
what makes citations point at real text. Never drop it during chunking.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str                       # stable hash of (doc_id, char_span)
    doc_id: str
    text: str
    source: str                   # filename / URL — shown in citations
    page: Optional[int] = None
    section: Optional[str] = None
    char_start: int = 0
    char_end: int = 0


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


class Citation(BaseModel):
    chunk_id: str
    source: str
    page: Optional[int] = None
    quote: str                    # exact supporting span (verified against chunk)


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class Answer(BaseModel):
    text: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    retrieved: list[ScoredChunk] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)


# --- Eval ---

class LabeledQ(BaseModel):
    id: str
    question: str
    expected_answer: Optional[str] = None
    expected_sources: list[str] = Field(default_factory=list)
    out_of_corpus: bool = False


class QuestionResult(BaseModel):
    id: str
    question: str
    answer: str
    refused: bool
    retrieved_sources: list[str]
    metrics: dict[str, float]


class EvalRecord(BaseModel):
    run_id: str
    config_hash: str
    config: dict
    aggregate: dict[str, float]
    per_question: list[QuestionResult]
    created_at: str
