"""Build the README progression table from stored eval runs.

This table — scores climbing naive -> hybrid -> reranked -> tuned (and agent vs.
single-shot) — is the headline artifact of the whole project.
"""
from __future__ import annotations

from pathlib import Path

from .eval.store import load_all

_COLS = [
    "retrieval_hit_rate",
    "context_precision",
    "refusal_accuracy",
    "citation_coverage",
    "faithfulness",
    "answer_correctness",
]


def progression_table() -> str:
    runs = load_all()
    if not runs:
        return "No eval runs yet. Run `python experiments/run_grid.py ./data/eval_set.json --mock`."

    header = "| run | config | " + " | ".join(_COLS) + " |"
    sep = "|" + "---|" * (len(_COLS) + 2)
    rows = [header, sep]
    for r in runs:
        cfg = r.config
        tag = (f"hybrid={cfg.get('use_hybrid')},rerank={cfg.get('use_reranker')},"
               f"chunk={cfg.get('chunker')},agent={cfg.get('use_agent')}")
        cells = [f"{r.aggregate[c]:.3f}" if c in r.aggregate else "—" for c in _COLS]
        rows.append(f"| {r.run_id[:20]} | {tag} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_progression(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "# Eval progression\n\n" + progression_table() + "\n"
    path.write_text(body, encoding="utf-8")
    return path
