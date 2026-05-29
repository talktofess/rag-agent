"""Document loaders: raw files -> RawDoc with structure preserved.

Page boundaries and headings survive here because chunking downstream needs
them to attach citation metadata. Collapsing a PDF to a single string would
throw away the page numbers your citations depend on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".pdf", ".html", ".htm", ".txt", ".md"}


@dataclass
class Page:
    page_no: int | None
    text: str


@dataclass
class RawDoc:
    doc_id: str
    source: str               # filename, shown in citations
    pages: list[Page] = field(default_factory=list)


def _load_pdf(path: Path) -> RawDoc:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [Page(page_no=i + 1, text=(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    return RawDoc(doc_id=path.stem, source=path.name, pages=pages)


def _load_html(path: Path) -> RawDoc:
    import trafilatura

    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = trafilatura.extract(raw) or ""
    if not text:  # fallback to bs4 plain text
        from bs4 import BeautifulSoup

        text = BeautifulSoup(raw, "html.parser").get_text("\n")
    return RawDoc(doc_id=path.stem, source=path.name, pages=[Page(page_no=None, text=text)])


def _load_text(path: Path) -> RawDoc:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return RawDoc(doc_id=path.stem, source=path.name, pages=[Page(page_no=None, text=text)])


def load_path(path: str | Path) -> RawDoc:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix in {".html", ".htm"}:
        return _load_html(path)
    if suffix in {".txt", ".md"}:
        return _load_text(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def load_dir(directory: str | Path) -> list[RawDoc]:
    directory = Path(directory)
    docs: list[RawDoc] = []
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            docs.append(load_path(p))
    return docs
