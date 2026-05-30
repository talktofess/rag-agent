from rag.eval import metrics
from rag.schemas import Chunk, LabeledQ, ScoredChunk


def _sc(source: str) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(id=source, doc_id=source, text="t", source=source), score=1.0)


def test_context_precision_rewards_relevant_context():
    q = LabeledQ(id="q", question="?", expected_sources=["a.md"])
    # 2 of 4 retrieved chunks are from the expected source.
    retrieved = [_sc("a.md"), _sc("a.md"), _sc("b.md"), _sc("c.md")]
    assert metrics.context_precision(q, retrieved) == 0.5


def test_context_precision_zero_without_expectation():
    q = LabeledQ(id="q", question="?", out_of_corpus=True)
    assert metrics.context_precision(q, [_sc("a.md")]) == 0.0


def test_retrieval_hit_and_refusal():
    q = LabeledQ(id="q", question="?", expected_sources=["a.md"])
    assert metrics.retrieval_hit(q, [_sc("a.md")]) == 1.0
    assert metrics.retrieval_hit(q, [_sc("b.md")]) == 0.0
    oof = LabeledQ(id="o", question="?", out_of_corpus=True)
    assert metrics.refusal_correct(oof, refused=True) == 1.0
    assert metrics.refusal_correct(oof, refused=False) == 0.0
