"""Layer 5 discipline: prove the agent path doesn't regress simple questions,
and that it actually decomposes multi-part questions across sources. Offline
(mock providers), so it runs in CI.
"""
from pathlib import Path

from rag import settings
from rag.config import Config

CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"
EVALSET = Path(__file__).resolve().parent.parent / "data" / "eval_set.json"


def _redirect(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(settings, "BM25_DIR", tmp_path / "bm25")
    monkeypatch.setattr(settings, "EVAL_RUNS_DIR", tmp_path / "runs")


def test_agent_does_not_regress_simple_questions(tmp_path, monkeypatch):
    _redirect(tmp_path, monkeypatch)
    from rag.eval.dataset import load_dataset
    from rag.eval.runner import run_eval
    from rag.ingest.pipeline import ingest_dir

    ingest_dir(CORPUS, Config(), mock=True)
    ds = load_dataset(EVALSET)
    base = run_eval(Config(use_agent=False), ds, run_id="base", created_at="t",
                    use_llm_judges=False, mock=True)
    agent = run_eval(Config(use_agent=True), ds, run_id="agent", created_at="t",
                     use_llm_judges=False, mock=True)
    # The agent must not make the easy metrics worse.
    assert agent.aggregate["retrieval_hit_rate"] >= base.aggregate["retrieval_hit_rate"]
    assert agent.aggregate["refusal_accuracy"] >= base.aggregate["refusal_accuracy"]


def test_agent_decomposes_multipart_query(tmp_path, monkeypatch):
    _redirect(tmp_path, monkeypatch)
    from rag.ingest.pipeline import ingest_dir
    from rag.query import build_pipeline

    ingest_dir(CORPUS, Config(), mock=True)
    pipe = build_pipeline(Config(use_agent=True), mock=True)
    ans = pipe.answer("What is the warranty and how do I reset the Rover X1?")
    sources = {sc.chunk.source for sc in ans.retrieved}
    assert len(sources) >= 2  # decomposition retrieved from multiple documents
