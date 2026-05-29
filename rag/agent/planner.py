"""Agentic control layer (Layer 5, gated by cfg.use_agent).

The planner makes two decisions before the single-shot path runs:
  1. Does this query even need retrieval? (greetings, arithmetic do not)
  2. Should it be decomposed into sub-questions, each retrieved separately?

`Planner` uses a cheap LLM (Haiku by default) to plan via structured JSON, and
falls back to deterministic heuristics if no LLM is wired or the model output is
unparseable — so the agent path degrades safely rather than crashing.

The discipline that makes this worth doing: re-run the FULL eval set with
use_agent on and prove it didn't regress simple questions while helping hard
ones. Agents routinely make easy things worse — catching that is the skill.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .tools import REGISTRY


@dataclass
class Plan:
    need_retrieval: bool = True
    sub_queries: list[str] = field(default_factory=list)
    tool: str | None = None
    tool_input: str | None = None


_ARITH = re.compile(r"^[\d\s+\-*/().%]+$")


def heuristic_plan(query: str) -> Plan:
    """Deterministic fallback — no LLM, no cost. Also the unit-test baseline."""
    q = query.strip()
    if _ARITH.match(q) and any(ch.isdigit() for ch in q):
        return Plan(need_retrieval=False, tool="calculator", tool_input=q)
    parts = [p.strip() for p in re.split(r"\?|\band\b", q) if len(p.strip()) > 8]
    sub_queries = parts if len(parts) > 1 else [q]
    return Plan(need_retrieval=True, sub_queries=sub_queries)


def _tool_catalog() -> str:
    return "\n".join(f"- {t.name}: {t.description}" for t in REGISTRY.values())


_PLAN_SYSTEM = """You are the planner for a retrieval-augmented QA agent. Decide
how to handle a user query. Output ONLY a JSON object, no prose.

Available tools:
{tools}

JSON shape:
{{
  "need_retrieval": <true|false>,   // false for greetings, chit-chat, or pure tool tasks
  "sub_queries": ["..."],           // 1 item for simple Qs; split multi-part Qs into focused sub-questions
  "tool": <"name"|null>,            // a tool to call instead of/before retrieval, or null
  "tool_input": <"..."|null>        // the input string for that tool, or null
}}

Rules:
- If the query is answerable by a tool alone (e.g. arithmetic), set need_retrieval=false and pick the tool.
- Only decompose when the query genuinely has multiple distinct information needs.
- Never invent a tool that isn't listed.
"""


def _parse_plan(text: str) -> Plan:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    data = json.loads(m.group(0) if m else text)
    tool = data.get("tool")
    if tool and tool not in REGISTRY:
        tool = None
    subs = [s for s in (data.get("sub_queries") or []) if isinstance(s, str) and s.strip()]
    return Plan(
        need_retrieval=bool(data.get("need_retrieval", True)),
        sub_queries=subs or [],
        tool=tool,
        tool_input=data.get("tool_input"),
    )


class Planner:
    def __init__(self, llm=None) -> None:
        self.llm = llm

    def plan(self, query: str) -> Plan:
        if self.llm is None:
            return heuristic_plan(query)
        try:
            system = _PLAN_SYSTEM.format(tools=_tool_catalog())
            result = self.llm.complete(system, f"Query: {query}")
            plan = _parse_plan(result.text)
            if not plan.sub_queries and plan.need_retrieval:
                plan.sub_queries = [query]
            return plan
        except Exception:
            # Any failure (unparseable output, API error) -> safe deterministic path.
            return heuristic_plan(query)


def run_tool(name: str, tool_input: str) -> str:
    tool = REGISTRY.get(name)
    if not tool:
        return f"(no such tool: {name})"
    try:
        return tool.run(tool_input)
    except Exception as e:  # tools must never crash the request
        return f"(tool error: {e})"
