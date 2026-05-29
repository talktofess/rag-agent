"""The online query pipeline + a factory that builds it from a Config.

`build_pipeline(cfg)` is the single place where a Config becomes a live system.
Both the API and the eval runner go through it, so they can never drift.
"""
from __future__ import annotations

from .agent.planner import Planner, run_tool
from .config import Config
from .generate.answerer import Answerer
from .generate.llm import AnthropicLLM
from .index.bm25_store import BM25Store
from .index.chroma_store import ChromaStore
from .retrieve.embedder import make_embedder
from .retrieve.retriever import Retriever
from .schemas import Answer, ScoredChunk


class QueryPipeline:
    def __init__(self, cfg: Config, mock: bool = False) -> None:
        self.cfg = cfg
        if mock:
            from .mock import MockEmbedder, MockKeywordStore, MockLLM, MockVectorStore

            embedder, vs, kw, llm = (
                MockEmbedder(), MockVectorStore(), MockKeywordStore(), MockLLM(),
            )
        else:
            embedder = make_embedder(cfg.embed_model)
            vs, kw = ChromaStore(), BM25Store()
            llm = AnthropicLLM(cfg.llm_model, cfg.max_tokens, cfg.temperature)

        self.retriever = Retriever(cfg, embedder, vs, kw, mock=mock)
        self.answerer = Answerer(cfg, llm)
        # Planner only spins up its (cheap) LLM when the agent path is enabled
        # and we're not in offline mock mode.
        self.planner = (
            Planner(AnthropicLLM(cfg.planner_model, max_tokens=512, temperature=0.0))
            if cfg.use_agent and not mock
            else Planner(None)
        )

    def _dedup(self, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        seen, out = set(), []
        for sc in chunks:
            if sc.chunk.id not in seen:
                seen.add(sc.chunk.id)
                out.append(sc)
        return out

    def answer(self, query: str) -> Answer:
        if not self.cfg.use_agent:
            chunks = self.retriever.retrieve(query)
            return self.answerer.answer(query, chunks)

        # --- agentic path (Layer 5) ---
        p = self.planner.plan(query)
        if not p.need_retrieval and p.tool:
            result = run_tool(p.tool, p.tool_input or query)
            return Answer(text=result, refused=False)

        collected: list[ScoredChunk] = []
        for sub in p.sub_queries:
            collected.extend(self.retriever.retrieve(sub))
        chunks = self._dedup(collected)[: self.cfg.final_n]
        return self.answerer.answer(query, chunks)


def build_pipeline(cfg: Config, mock: bool = False) -> QueryPipeline:
    return QueryPipeline(cfg, mock=mock)
