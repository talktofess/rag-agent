"""Layer 4 experiment grid: sweep one variable at a time, re-run evals, let the
scores decide. Each Config's hash keys its run; `python -m rag.cli report`
renders the progression table afterward.

Usage:  python experiments/run_grid.py ./data/eval_set.json
"""
from __future__ import annotations

import datetime as dt
import sys

from rag.config import Config
from rag.eval.dataset import load_dataset
from rag.eval.runner import run_eval

# Naive -> hybrid -> reranked -> tuned. Add/remove rows to explore.
GRID = [
    Config(use_hybrid=False, use_reranker=False),                 # naive dense
    Config(use_hybrid=True, use_reranker=False),                  # + hybrid
    Config(use_hybrid=True, use_reranker=True),                   # + reranker
    Config(use_hybrid=True, use_reranker=True, chunker="by_section"),  # + chunking
]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python experiments/run_grid.py <eval_set.json>")
    dataset = load_dataset(sys.argv[1])

    for i, cfg in enumerate(GRID):
        now = dt.datetime.now().isoformat(timespec="seconds")
        run_id = f"grid{i}-{cfg.hash}"
        print(f"\n=== [{i}] config {cfg.hash}  hybrid={cfg.use_hybrid} rerank={cfg.use_reranker} chunk={cfg.chunker}")
        rec = run_eval(cfg, dataset, run_id=run_id, created_at=now)
        print(rec.aggregate)


if __name__ == "__main__":
    main()
