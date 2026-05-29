"""FastAPI app: /query (streaming), /health.

Run:  uvicorn rag.api.main:app --reload
"""
from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..config import DEFAULT, Config
from ..generate.answerer import build_context
from ..query import build_pipeline

app = FastAPI(title="RAG Agent with Evals")

# Built once at startup; embedder/reranker model loads are cached.
_pipeline = build_pipeline(DEFAULT)


class QueryRequest(BaseModel):
    query: str
    stream: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "config_hash": DEFAULT.hash, "model": DEFAULT.llm_model}


@app.post("/query")
def query(req: QueryRequest):
    if not req.stream:
        ans = _pipeline.answer(req.query)
        return ans.model_dump()

    # Streaming: retrieve first, then stream tokens, then emit citations footer.
    chunks = _pipeline.retriever.retrieve(req.query)
    context = build_context(chunks)
    system = _pipeline.answerer.system
    user = f"Context:\n{context}\n\nQuestion: {req.query}"

    def gen():
        for delta in _pipeline.answerer.llm.stream(system, user):
            yield delta
        footer = {"sources": [sc.chunk.source for sc in chunks]}
        yield "\n\n" + json.dumps(footer)

    return StreamingResponse(gen(), media_type="text/plain")
