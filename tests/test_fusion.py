from rag.retrieve.fusion import reciprocal_rank_fusion
from rag.schemas import Chunk, ScoredChunk


def _sc(cid: str, score: float) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(id=cid, doc_id="d", text="t", source="s"), score=score)


def test_rrf_rewards_agreement_across_rankings():
    dense = [_sc("a", 0.9), _sc("b", 0.8), _sc("c", 0.1)]
    sparse = [_sc("c", 5.0), _sc("a", 4.0), _sc("z", 1.0)]
    fused = reciprocal_rank_fusion([dense, sparse])
    ids = [s.chunk.id for s in fused]
    # 'a' appears high in both lists -> should rank first.
    assert ids[0] == "a"
    assert set(ids) == {"a", "b", "c", "z"}  # union, deduped
