"""Load the labeled eval set (your Layer 0 hand-written Q&A)."""
from __future__ import annotations

import json
from pathlib import Path

from ..schemas import LabeledQ


def load_dataset(path: str | Path) -> list[LabeledQ]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [LabeledQ(**item) for item in raw]
