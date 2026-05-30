"""Command-line entry points.

  python -m rag.cli ingest ./data/corpus
  python -m rag.cli ask "your question"
  python -m rag.cli eval ./data/eval_set.json
  python -m rag.cli report

Add --mock to ingest/ask/eval to run fully offline (no API key, no ML deps).
"""
from __future__ import annotations

import argparse
import json

from .config import DEFAULT


def _cmd_ingest(args) -> None:
    from .ingest.pipeline import ingest_dir

    n = ingest_dir(args.path, DEFAULT, mock=args.mock)
    tag = " [mock]" if args.mock else ""
    print(f"Ingested {n} chunks from {args.path} (config {DEFAULT.hash}){tag}.")


def _cmd_ask(args) -> None:
    from .query import build_pipeline

    ans = build_pipeline(DEFAULT, mock=args.mock).answer(args.question)
    if ans.refused:
        print("[refused] Not enough grounded context to answer.")
        return
    print(ans.text)
    for c in ans.citations:
        loc = f" p.{c.page}" if c.page is not None else ""
        print(f"  - {c.source}{loc}: \"{c.quote[:80]}\"")
    print(f"\n(cost ${ans.usage.cost_usd:.5f}, {ans.usage.latency_ms:.0f} ms)")


def _cmd_eval(args) -> None:
    import sys

    from .eval.dataset import load_dataset
    from .eval.runner import run_eval

    dataset = load_dataset(args.path)
    # Timestamp/run_id supplied by the caller (kept deterministic for the harness).
    import datetime as _dt

    now = _dt.datetime.now().isoformat(timespec="seconds")
    run_id = f"run-{DEFAULT.hash}-{now.replace(':', '').replace('-', '')}"
    rec = run_eval(DEFAULT, dataset, run_id=run_id, created_at=now,
                   use_llm_judges=not args.cheap, mock=args.mock)
    print(json.dumps(rec.aggregate, indent=2))
    print(f"\nSaved run {rec.run_id}")

    # Regression gate: exit non-zero if the chosen metric dropped below threshold.
    if args.gate is not None:
        score = rec.aggregate.get(args.gate_metric)
        if score is None:
            print(f"GATE: metric '{args.gate_metric}' not in this run.", file=sys.stderr)
            sys.exit(2)
        ok = score >= args.gate
        print(f"GATE {'PASS' if ok else 'FAIL'}: {args.gate_metric}={score:.3f} "
              f"(threshold {args.gate:.3f})", file=sys.stderr)
        sys.exit(0 if ok else 1)


def _cmd_report(args) -> None:
    from .report import progression_table, write_progression

    print(progression_table())
    if args.out:
        path = write_progression(args.out)
        print(f"\nWrote {path}")


def _cmd_grid(args) -> None:
    """Layer 4: sweep configs against the eval set, persist runs, write the
    progression table. Offline with --mock."""
    import datetime as _dt

    from .config import Config
    from .eval.dataset import load_dataset
    from .eval.runner import run_eval
    from .report import write_progression

    if args.fresh:
        for p in _runs_glob():
            p.unlink()
    dataset = load_dataset(args.path)
    grid = [
        ("naive", Config(use_hybrid=False, use_reranker=False)),
        ("hybrid", Config(use_hybrid=True, use_reranker=False)),
        ("reranked", Config(use_hybrid=True, use_reranker=True)),
        ("by_section", Config(use_hybrid=True, use_reranker=True, chunker="by_section")),
        ("agent", Config(use_hybrid=True, use_reranker=True, use_agent=True)),
    ]
    for name, cfg in grid:
        now = _dt.datetime.now().isoformat(timespec="seconds")
        rec = run_eval(cfg, dataset, run_id=f"{name}-{cfg.hash}", created_at=now,
                       use_llm_judges=not args.cheap, mock=args.mock)
        print(f"{name:12s} {rec.aggregate}")
    print(f"\n{write_progression(args.out)}")


def _runs_glob():
    from . import settings

    return list(settings.EVAL_RUNS_DIR.glob("*.json"))


def main() -> None:
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(required=True)

    pi = sub.add_parser("ingest"); pi.add_argument("path")
    pi.add_argument("--mock", action="store_true", help="offline mock providers")
    pi.set_defaults(fn=_cmd_ingest)
    pa = sub.add_parser("ask"); pa.add_argument("question")
    pa.add_argument("--mock", action="store_true", help="offline mock providers")
    pa.set_defaults(fn=_cmd_ask)
    pe = sub.add_parser("eval"); pe.add_argument("path")
    pe.add_argument("--mock", action="store_true", help="offline mock providers")
    pe.add_argument("--cheap", action="store_true", help="skip LLM judges (CI-fast)")
    pe.add_argument("--gate", type=float, default=None,
                    help="fail (exit 1) if --gate-metric is below this threshold")
    pe.add_argument("--gate-metric", default="retrieval_hit_rate",
                    help="metric the gate checks (default: retrieval_hit_rate)")
    pe.set_defaults(fn=_cmd_eval)
    pr = sub.add_parser("report")
    pr.add_argument("--out", default=None, help="also write the progression table to this file")
    pr.set_defaults(fn=_cmd_report)

    pg = sub.add_parser("grid", help="Layer 4: sweep configs, score, write progression table")
    pg.add_argument("path")
    pg.add_argument("--mock", action="store_true", help="offline mock providers")
    pg.add_argument("--cheap", action="store_true", help="skip LLM judges")
    pg.add_argument("--fresh", action="store_true", help="clear stored runs first")
    pg.add_argument("--out", default="results/progression.md")
    pg.set_defaults(fn=_cmd_grid)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
