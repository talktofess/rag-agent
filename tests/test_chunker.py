from rag.config import Config
from rag.ingest.chunker import chunk_doc
from rag.ingest.loaders import Page, RawDoc


def _doc(text: str) -> RawDoc:
    return RawDoc(doc_id="d1", source="d1.txt", pages=[Page(page_no=1, text=text)])


def test_metadata_propagates_to_every_chunk():
    doc = _doc(" ".join(f"word{i}" for i in range(1200)))
    cfg = Config(chunk_size=100, chunk_overlap=10)
    chunks = chunk_doc(doc, cfg)
    assert len(chunks) > 1
    for c in chunks:
        assert c.source == "d1.txt"
        assert c.page == 1
        assert c.char_end > c.char_start  # spans are real -> citations resolvable


def test_chunk_ids_are_stable_and_unique():
    doc = _doc(" ".join(f"w{i}" for i in range(500)))
    cfg = Config(chunk_size=100, chunk_overlap=0)
    ids = [c.id for c in chunk_doc(doc, cfg)]
    assert len(ids) == len(set(ids))  # unique
    assert [c.id for c in chunk_doc(doc, cfg)] == ids  # deterministic
