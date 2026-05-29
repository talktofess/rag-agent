"""LLM-as-judge metrics. Fixed, versioned rubrics so scores are comparable
across runs. SPOT-CHECK these judges against your own human grades on ~10
questions before trusting them — an unvalidated judge is just vibes.
"""
from __future__ import annotations

import re

from ..generate.llm import LLM

_FAITHFULNESS = """You are a strict grader. Given an ANSWER and the CONTEXT it
was supposed to be based on, decide what fraction of the answer's factual claims
are directly supported by the context.

Respond with ONLY a number from 0.0 to 1.0 (1.0 = fully supported, 0.0 = not
supported / contradicted). No other text.

CONTEXT:
{context}

ANSWER:
{answer}
"""

_CORRECTNESS = """You are a strict grader. Compare a MODEL ANSWER against the
REFERENCE ANSWER for the same question. Score how correct the model answer is.

Respond with ONLY a number from 0.0 to 1.0 (1.0 = fully correct and complete,
0.5 = partially correct, 0.0 = wrong or missing). No other text.

QUESTION: {question}

REFERENCE ANSWER:
{reference}

MODEL ANSWER:
{answer}
"""


def _parse_score(text: str) -> float:
    m = re.search(r"[01](?:\.\d+)?", text.strip())
    if not m:
        return 0.0
    return max(0.0, min(1.0, float(m.group(0))))


def judge_faithfulness(judge: LLM, answer: str, context: str) -> float:
    if not answer.strip():
        return 1.0  # nothing claimed, nothing to be unfaithful about
    out = judge.complete("You output only a number.", _FAITHFULNESS.format(context=context, answer=answer))
    return _parse_score(out.text)


def judge_correctness(judge: LLM, question: str, reference: str, answer: str) -> float:
    out = judge.complete(
        "You output only a number.",
        _CORRECTNESS.format(question=question, reference=reference, answer=answer),
    )
    return _parse_score(out.text)
