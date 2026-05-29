from rag.config import Config
from rag.generate.answerer import Answerer
from rag.schemas import Chunk, ScoredChunk


class _FakeLLM:
    model_id = "fake"

    def __init__(self, payload: str):
        self._payload = payload

    def complete(self, system, user):
        from rag.generate.llm import LLMResult
        from rag.schemas import Usage

        return LLMResult(self._payload, Usage())

    def stream(self, system, user):
        yield self._payload


def _chunks():
    return [ScoredChunk(chunk=Chunk(id="c1", doc_id="d", text="The sky is blue.", source="s.txt"), score=1.0)]


def test_valid_citation_survives():
    payload = '{"answer":"The sky is blue.","refused":false,"citations":[{"chunk_id":"c1","quote":"sky is blue"}]}'
    a = Answerer(Config(), _FakeLLM(payload))
    ans = a.answer("what colour is the sky?", _chunks())
    assert not ans.refused
    assert len(ans.citations) == 1


def test_hallucinated_citation_is_dropped_and_answer_refused():
    # quote not present in any chunk -> dropped -> no grounding -> refusal
    payload = '{"answer":"The sky is green.","refused":false,"citations":[{"chunk_id":"c1","quote":"sky is green"}]}'
    a = Answerer(Config(), _FakeLLM(payload))
    ans = a.answer("what colour is the sky?", _chunks())
    assert ans.refused
