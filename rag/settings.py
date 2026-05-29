"""Infrastructure settings — paths, keys, collection name.

These are deliberately kept OUT of `Config` (config.py): they describe *where*
things live, not *what experiment* is running, so they must not affect the
config hash that keys eval runs.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ModuleNotFoundError:
    # python-dotenv isn't needed for offline mock mode; env vars still work.
    pass

ROOT = Path(__file__).resolve().parent.parent


def _path(env: str, default: Path) -> Path:
    p = Path(os.getenv(env, str(default)))
    return p


DATA_DIR = _path("RAG_DATA_DIR", ROOT / "data")
CHROMA_DIR = _path("RAG_CHROMA_DIR", ROOT / "storage" / "chroma")
BM25_DIR = _path("RAG_BM25_DIR", ROOT / "storage" / "bm25")
EVAL_RUNS_DIR = _path("RAG_EVAL_RUNS_DIR", ROOT / "storage" / "eval_runs")

COLLECTION = os.getenv("RAG_COLLECTION", "rag_chunks")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")


def ensure_dirs() -> None:
    for d in (DATA_DIR, CHROMA_DIR, BM25_DIR, EVAL_RUNS_DIR):
        d.mkdir(parents=True, exist_ok=True)
