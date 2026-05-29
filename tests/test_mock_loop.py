"""End-to-end offline smoke test: ingest -> ask -> eval, all via mock providers.
No API key, no ML deps — runs in CI's fast lane. Storage is redirected to a
tmp dir so the test leaves nothing behind.
"""
from rag import settings
from rag.config import Config


def _redirect(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(settings, "BM25_DIR", tmp_path / "bm25")
    monkeypatch.setattr(settings, "EVAL_RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path / "data")


def test_mock_loop_ingest_ask_eval(tmp_path, monkeypatch):
    _redirect(monkeypatch, tmp_path)

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "widget.md").write_text(
        "# Widget Manual\n\nThe widget weighs 5 kg and ships in a blue case.\n"
        "The warranty covers the widget for 12 months.\n",
        encoding="utf-8",
    )

    from rag.ingest.pipeline import ingest_dir

    assert ingest_dir(corpus, Config(), mock=True) >= 1

    from rag.query import build_pipeline

    pipe = build_pipeline(Config(), mock=True)

    grounded = pipe.answer("How long is the widget warranty?")
    assert not grounded.refused
    assert grounded.citations  # answer is backed by a verified citation

    refusal = pipe.answer("What is the airspeed of an unladen swallow?")
    assert refusal.refused  # out-of-corpus -> refuses

    # Eval runner produces a scorecard with the expected metrics.
    from rag.eval.runner import run_eval
    from rag.schemas import LabeledQ

    ds = [
        LabeledQ(id="a", question="How long is the widget warranty?",
                 expected_answer="12 months", expected_sources=["widget.md"]),
        LabeledQ(id="b", question="What is the airspeed of an unladen swallow?",
                 out_of_corpus=True),
    ]
    rec = run_eval(Config(), ds, run_id="t", created_at="t", mock=True)
    assert rec.aggregate["retrieval_hit_rate"] == 1.0
    assert rec.aggregate["refusal_accuracy"] == 1.0
