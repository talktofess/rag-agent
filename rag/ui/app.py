"""Minimal Streamlit UI so non-technical viewers can try the agent.

Run:  streamlit run rag/ui/app.py
"""
from __future__ import annotations

import streamlit as st

from rag.config import DEFAULT
from rag.query import build_pipeline


@st.cache_resource
def _pipeline():
    return build_pipeline(DEFAULT)


st.set_page_config(page_title="RAG Agent", page_icon="📚")
st.title("📚 RAG Agent with Evals")
st.caption(f"model: {DEFAULT.llm_model} · config {DEFAULT.hash}")

q = st.text_input("Ask a question about the corpus:")
if q:
    with st.spinner("Retrieving + answering…"):
        ans = _pipeline().answer(q)
    if ans.refused:
        st.warning("I don't have enough grounded context to answer that.")
    else:
        st.markdown(ans.text)
        st.subheader("Citations")
        for c in ans.citations:
            loc = f" — p.{c.page}" if c.page is not None else ""
            st.markdown(f"**{c.source}**{loc}: “{c.quote}”")
        st.caption(f"cost ${ans.usage.cost_usd:.5f} · {ans.usage.latency_ms:.0f} ms")
