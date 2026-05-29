"""Live grounding guardrail.

A cheap post-hoc check that every sentence of an answer is supported by the
retrieved context. Reuses the faithfulness judge so the online guardrail and the
offline eval metric share one definition of "grounded".
"""
from __future__ import annotations

from ..config import Config
from ..schemas import Answer
from .llm import LLM


def grounding_score(cfg: Config, judge_llm: LLM, answer: Answer) -> float:
    if answer.refused or not answer.text:
        return 1.0
    from ..eval.judge import judge_faithfulness  # local import avoids cycle

    context = "\n\n".join(sc.chunk.text for sc in answer.retrieved)
    return judge_faithfulness(judge_llm, answer.text, context)
