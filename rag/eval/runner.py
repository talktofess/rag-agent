"""The eval harness — the heart of the project.

Runs the full labeled set through the live query pipeline (built from the same
Config the API uses), scores four metrics, and persists a scorecard tied to the
config hash. Now every change is measurable.

Metrics:
  retrieval_hit_rate  cheap, no LLM  — did the right source make top-k?
  refusal_accuracy    cheap, no LLM  — right call on in/out-of-corpus?
  faithfulness        LLM judge      — is the answer supported by context?
  answer_correctness  LLM judge      — does it match the reference answer?

The two cheap metrics gate every commit; the LLM-judged ones can run on a subset
or nightly to keep CI cheap.
"""
from __future__ import annotations

from ..config import Config
from ..generate.answerer import build_context
from ..generate.llm import AnthropicLLM
from ..query import build_pipeline
from ..schemas import EvalRecord, LabeledQ, QuestionResult
from . import metrics, store
from .judge import judge_correctness, judge_faithfulness


def _aggregate(results: list[QuestionResult]) -> dict[str, float]:
    if not results:
        return {}
    keys = set().union(*(r.metrics.keys() for r in results))
    agg: dict[str, float] = {}
    for key in keys:
        vals = [r.metrics[key] for r in results if key in r.metrics]
        agg[key] = round(sum(vals) / len(vals), 4) if vals else 0.0
    return agg


def run_eval(
    cfg: Config,
    dataset: list[LabeledQ],
    run_id: str,
    created_at: str,
    use_llm_judges: bool = True,
    mock: bool = False,
) -> EvalRecord:
    """run_id and created_at are passed in (not generated) so runs are
    reproducible and the caller controls timestamping."""
    pipeline = build_pipeline(cfg, mock=mock)
    judge = None
    if use_llm_judges:
        if mock:
            from ..mock import MockLLM

            judge = MockLLM()
        else:
            judge = AnthropicLLM(cfg.judge_model, max_tokens=16, temperature=0.0)

    results: list[QuestionResult] = []
    for q in dataset:
        ans = pipeline.answer(q.question)
        retrieved = ans.retrieved

        # refusal_accuracy applies to every question; retrieval_hit_rate only to
        # in-corpus ones (a question with no correct source can't "hit").
        m: dict[str, float] = {"refusal_accuracy": metrics.refusal_correct(q, ans.refused)}
        if not q.out_of_corpus:
            m["retrieval_hit_rate"] = metrics.retrieval_hit(q, retrieved)
            m["context_precision"] = metrics.context_precision(q, retrieved)
        # citation_coverage: when we DID answer, did we ground it with a citation?
        if not ans.refused:
            m["citation_coverage"] = 1.0 if ans.citations else 0.0

        if use_llm_judges and judge is not None and not ans.refused and ans.text:
            context = build_context(retrieved)
            m["faithfulness"] = judge_faithfulness(judge, ans.text, context)
            if q.expected_answer:
                m["answer_correctness"] = judge_correctness(
                    judge, q.question, q.expected_answer, ans.text
                )

        results.append(
            QuestionResult(
                id=q.id,
                question=q.question,
                answer=ans.text,
                refused=ans.refused,
                retrieved_sources=[sc.chunk.source for sc in retrieved],
                metrics=m,
            )
        )

    record = EvalRecord(
        run_id=run_id,
        config_hash=cfg.hash,
        config=cfg.model_dump(),
        aggregate=_aggregate(results),
        per_question=results,
        created_at=created_at,
    )
    store.save(record)
    return record
