"""Prompt assembly + answer parsing + citation enforcement.

Citation enforcement is the reliability feature: a citation whose quote does not
actually appear in its chunk is a hallucinated citation and is dropped (and
flagged in `unverified`). An answer with no surviving citations is downgraded to
a refusal — grounded-or-nothing.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..config import Config
from ..schemas import Answer, Citation, ScoredChunk
from .llm import LLM

_PROMPTS = Path(__file__).parent / "prompts"


def load_prompt(version: str) -> str:
    return (_PROMPTS / f"{version}_answer.txt").read_text(encoding="utf-8")


def build_context(chunks: list[ScoredChunk]) -> str:
    blocks = []
    for sc in chunks:
        c = sc.chunk
        loc = f"{c.source}" + (f" p.{c.page}" if c.page is not None else "")
        blocks.append(f"[CHUNK {c.id} | {loc}]\n{c.text}")
    return "\n\n".join(blocks)


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _extract_json(text: str) -> dict:
    text = text.strip()
    # tolerate ```json fences or surrounding prose
    fence = re.search(r"\{.*\}", text, re.DOTALL)
    if fence:
        text = fence.group(0)
    return json.loads(text)


class Answerer:
    def __init__(self, cfg: Config, llm: LLM) -> None:
        self.cfg = cfg
        self.llm = llm
        self.system = load_prompt(cfg.prompt_version)

    def _verify_citations(self, raw_cites: list[dict], chunks: list[ScoredChunk]) -> tuple[list[Citation], int]:
        by_id = {sc.chunk.id: sc.chunk for sc in chunks}
        verified: list[Citation] = []
        unverified = 0
        for rc in raw_cites:
            cid = rc.get("chunk_id", "")
            quote = rc.get("quote", "")
            chunk = by_id.get(cid)
            if chunk and _normalize(quote) and _normalize(quote) in _normalize(chunk.text):
                verified.append(
                    Citation(chunk_id=cid, source=chunk.source, page=chunk.page, quote=quote)
                )
            else:
                unverified += 1
        return verified, unverified

    def answer(self, query: str, chunks: list[ScoredChunk]) -> Answer:
        context = build_context(chunks)
        user = f"Context:\n{context}\n\nQuestion: {query}"
        result = self.llm.complete(self.system, user)

        try:
            parsed = _extract_json(result.text)
        except Exception:
            # Unparseable model output -> treat as refusal rather than guess.
            return Answer(text="", refused=True, retrieved=chunks, usage=result.usage)

        if parsed.get("refused"):
            return Answer(text="", refused=True, retrieved=chunks, usage=result.usage)

        verified, _ = self._verify_citations(parsed.get("citations", []), chunks)
        answer_text = (parsed.get("answer") or "").strip()

        # Grounded-or-nothing: an answer with zero verifiable citations is unsafe.
        if not verified or not answer_text:
            return Answer(text="", refused=True, retrieved=chunks, usage=result.usage)

        return Answer(
            text=answer_text,
            citations=verified,
            refused=False,
            retrieved=chunks,
            usage=result.usage,
        )
