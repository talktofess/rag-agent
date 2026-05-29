"""Persist eval runs keyed by config_hash. This persistence is what makes the
Layer 4 README progression table possible — every score is reproducibly tied to
the exact config that produced it.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import settings
from ..schemas import EvalRecord


def save(record: EvalRecord) -> Path:
    settings.ensure_dirs()
    path = settings.EVAL_RUNS_DIR / f"{record.run_id}.json"
    path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_all() -> list[EvalRecord]:
    settings.ensure_dirs()
    out: list[EvalRecord] = []
    for p in sorted(settings.EVAL_RUNS_DIR.glob("*.json")):
        out.append(EvalRecord(**json.loads(p.read_text(encoding="utf-8"))))
    return out
