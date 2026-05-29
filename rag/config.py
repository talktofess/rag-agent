"""Experiment configuration.

One frozen `Config` == one experiment. Its `hash` keys every eval run, so a
score in the README progression table is always traceable to the exact knobs
that produced it. Change a field, re-run evals, record the delta.
"""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel


class Config(BaseModel):
    model_config = {"frozen": True}

    # --- LLM (hosted Claude) ---
    llm_model: str = "claude-sonnet-4-6"
    judge_model: str = "claude-sonnet-4-6"
    planner_model: str = "claude-haiku-4-5-20251001"  # cheap: planning is classification
    max_tokens: int = 1024
    temperature: float = 0.0

    # --- Embeddings (local, free, CPU-fine) ---
    embed_model: str = "BAAI/bge-small-en-v1.5"

    # --- Chunking ---
    chunker: Literal["fixed", "by_section"] = "fixed"
    chunk_size: int = 500       # approx tokens (~words) per chunk
    chunk_overlap: int = 50

    # --- Retrieval ---
    k: int = 20                 # candidates fetched per retriever
    final_n: int = 5            # chunks actually handed to the LLM
    use_hybrid: bool = True     # dense + BM25 fused via RRF
    use_reranker: bool = True   # cross-encoder rerank of the fused set
    reranker_model: str = "BAAI/bge-reranker-base"

    # --- Generation ---
    prompt_version: str = "v1"

    # --- Agent (Layer 5) ---
    use_agent: bool = False

    @property
    def hash(self) -> str:
        payload = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:12]


DEFAULT = Config()
