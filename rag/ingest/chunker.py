"""Chunking strategies.

A *strategy*, not a function, because Layer 4 compares fixed vs. by_section and
the eval harness scores the difference. Every strategy MUST propagate
source/page/section/char_span onto each chunk — that is what makes citations
resolvable.

Token counting is approximated by whitespace words (words ~= tokens for English
prose). Good enough to make chunk_size a meaningful, comparable knob; swap in a
real tokenizer later without changing the interface.
"""
from __future__ import annotations

import hashlib
import re

from ..config import Config
from ..schemas import Chunk
from .loaders import RawDoc

_HEADING = re.compile(r"^(#{1,6}\s+.+|[A-Z][A-Z0-9 \-]{6,})$", re.MULTILINE)


def _chunk_id(doc_id: str, start: int, end: int) -> str:
    return hashlib.sha256(f"{doc_id}:{start}:{end}".encode()).hexdigest()[:16]


def _fixed_split(text: str, size: int, overlap: int) -> list[tuple[str, int, int]]:
    """Split into ~`size`-word windows with `overlap`-word stride back."""
    words = list(re.finditer(r"\S+", text))
    if not words:
        return []
    out: list[tuple[str, int, int]] = []
    step = max(1, size - overlap)
    for i in range(0, len(words), step):
        window = words[i : i + size]
        if not window:
            break
        start = window[0].start()
        end = window[-1].end()
        out.append((text[start:end], start, end))
        if i + size >= len(words):
            break
    return out


def _sections(text: str) -> list[tuple[str | None, str, int]]:
    """Yield (section_title, section_text, char_offset)."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [(None, text, 0)]
    spans: list[tuple[str | None, str, int]] = []
    for idx, m in enumerate(matches):
        title = m.group(0).strip().lstrip("#").strip()
        body_start = m.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        spans.append((title, text[body_start:body_end], body_start))
    return spans


def chunk_doc(doc: RawDoc, cfg: Config) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in doc.pages:
        if cfg.chunker == "by_section":
            units = _sections(page.text)
        else:
            units = [(None, page.text, 0)]

        for section_title, section_text, base in units:
            for piece, s, e in _fixed_split(section_text, cfg.chunk_size, cfg.chunk_overlap):
                piece = piece.strip()
                if not piece:
                    continue
                start, end = base + s, base + e
                chunks.append(
                    Chunk(
                        id=_chunk_id(doc.doc_id, start, end),
                        doc_id=doc.doc_id,
                        text=piece,
                        source=doc.source,
                        page=page.page_no,
                        section=section_title,
                        char_start=start,
                        char_end=end,
                    )
                )
    return chunks


def chunk_docs(docs: list[RawDoc], cfg: Config) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_doc(d, cfg))
    return out
