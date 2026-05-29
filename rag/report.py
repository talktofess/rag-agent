"""Build the README progression table from stored eval runs.

This table — scores climbing naive -> hybrid -> reranked -> tuned — is the
headline artifact of the whole project.
"""
from __future__ import annotations

from .eval.store import load_all

_COLS = ["retrieval_hit_rate", "refusal_accuracy", "faithfulness", "answer_correctness"]


def progression_table() -> str:
    runs = load_all()
    if not runs:
        return "No eval runs yet. Run `python -m rag.cli eval ./data/eval_set.json`."

    header = "| run | config | " + " | ".join(_COLS) + " |"
    sep = "|" + "---|" * (len(_COLS) + 2)
    rows = [header, sep]
    for r in runs:
        cfg = r.config
        tag = f"hybrid={cfg.get('use_hybrid')},rerank={cfg.get('use_reranker')},chunk={cfg.get('chunker')}"
        cells = [f"{r.aggregate.get(c, float('nan')):.3f}" if c in r.aggregate else "—" for c in _COLS]
        rows.append(f"| {r.run_id[:18]} | {tag} | " + " | ".join(cells) + " |")
    return "\n".join(rows)
