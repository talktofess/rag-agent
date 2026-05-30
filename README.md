# RAG Agent with Evals

A retrieval-augmented QA agent over a document corpus, built so that **every
component is swappable behind an interface and every swap is measurable by an
automated eval harness.** Answers are grounded with verified citations or
refused. Hosted on Claude.

> Implements the scope in [`../01-rag-agent-with-evals.md`](../01-rag-agent-with-evals.md).
> This is a **scaffold**: the architecture, seams, and harness are real and
> runnable; you supply a corpus and a labeled eval set.

## Architecture

```
INGEST   docs → loaders → chunker → embedder → ┌ Chroma (dense)
                              └──────────────── └ BM25  (sparse)
QUERY    q → [agent?] → embed → dense(+sparse→RRF) → rerank → prompt → Claude
             → answer + verified citations  (or refusal)
EVAL     labeled set → run pipeline → 4 metrics → scorecard keyed by config hash
```

| Layer | Module | Status |
|---|---|---|
| Schemas + protocols | `rag/schemas.py`, `rag/index/base.py`, `rag/retrieve/embedder.py`, `rag/generate/llm.py` | ✅ |
| Ingestion | `rag/ingest/` (loaders, chunker, pipeline) | ✅ |
| Indexes | `rag/index/` (Chroma dense, BM25 sparse) | ✅ |
| Retrieval | `rag/retrieve/` (embedder, RRF fusion, cross-encoder rerank) | ✅ |
| Generation | `rag/generate/` (Claude LLM, answerer, citation enforcement, grounding) | ✅ |
| **Eval harness** | `rag/eval/` (dataset, metrics, judge, runner, store) | ✅ |
| Iteration | `experiments/run_grid.py`, `rag/report.py` | ✅ |
| Agent (Layer 5) | `rag/agent/` (LLM-driven planner + heuristic fallback, tools) | ✅ |
| API + UI | `rag/api/main.py`, `rag/ui/app.py` | ✅ |
| CI + regression gate | `.github/workflows/ci.yml`, `eval --gate` | ✅ |

## Setup (Windows / PowerShell)

```powershell
cd "rag-agent"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then put your ANTHROPIC_API_KEY in .env
```

The first run downloads the local embedding + reranker models (a few hundred MB,
CPU-fine). No GPU required.

## Run it offline right now (no API key, no ML downloads)

A `--mock` mode swaps in pure-Python stand-ins for the embedder, both stores,
and the LLM, so the entire loop runs against the bundled `data/corpus` fixture
with only pydantic installed:

```powershell
cd "rag-agent"
python -m venv .venv ; .venv\Scripts\Activate.ps1
pip install -r requirements-test.txt          # just pydantic + pytest
python -m rag.cli ingest .\data\corpus --mock
python -m rag.cli ask "How long is the warranty on Acme robots?" --mock
python -m rag.cli ask "How much does the Rover X2 cost?" --mock   # -> refuses
python -m rag.cli eval .\data\eval_set.json --mock --gate 0.7
python -m rag.cli report
```

The mock LLM is a naive extractive answerer (it copies the best-matching line
from context), so its eval **scores are illustrative, not meaningful** — the
point is to exercise every seam (ingest, hybrid retrieval, citation
enforcement, refusal, the metrics, the scorecard) before you wire real Claude.
The bundled fixture is "Acme Robotics" product docs with a 10-question eval set
(8 in-corpus across 4 files + 2 out-of-corpus refusal probes).

## Usage (real providers)

```powershell
# 1. Drop your corpus (PDF/HTML/txt/md) into data/corpus/ then ingest:
python -m rag.cli ingest .\data\corpus

# 2. Ask a question (grounded answer + citations, or a refusal):
python -m rag.cli ask "your question here"

# 3. Write your labeled eval set (copy the template), then score the system:
Copy-Item .\data\eval_set.example.json .\data\eval_set.json
python -m rag.cli eval .\data\eval_set.json            # full (LLM judges)

# 4. Layer 4 — sweep configs (naive→hybrid→reranked→by_section→agent) and write
#    the progression table (offline-demoable with --mock):
python -m rag.cli grid .\data\eval_set.json --mock --cheap --fresh   # -> results/progression.md
python -m rag.cli eval .\data\eval_set.json --cheap    # CI-fast, no LLM judges

# 4. Sweep experiments and render the progression table:
python experiments\run_grid.py .\data\eval_set.json
python -m rag.cli report

# Regression gate (CI uses this — exits non-zero if the metric drops):
python -m rag.cli eval .\data\eval_set.json --cheap --gate 0.70 --gate-metric retrieval_hit_rate

# Serve it:
uvicorn rag.api.main:app --reload      # API at /query, /health
streamlit run rag\ui\app.py            # browser UI

# Tests (no API key needed — they stub the LLM):
pytest
```

## CI

`.github/workflows/ci.yml` has two jobs:
- **tests** — runs on every push/PR across Python 3.11/3.12, installs only
  `requirements-test.txt` (no ML deps, no API key), runs `pytest`. Fast.
- **eval-gate** — nightly + manual dispatch. Ingests a committed fixture corpus
  at `data/corpus/`, runs the cheap (no-LLM) metrics, and fails if
  `retrieval_hit_rate` drops below `0.70`. Needs an `ANTHROPIC_API_KEY` repo
  secret; auto-skips if no corpus is committed.

## Agent (Layer 5)

`cfg.use_agent=True` enables the planner: a cheap Haiku call decides whether a
query needs retrieval, whether to decompose it into sub-questions, and whether a
tool (e.g. `calculator`) should handle it — falling back to deterministic
heuristics if the LLM output is unparseable. Re-run the full eval set with the
agent on to prove it didn't regress simple questions.

## The six metrics

| Metric | How | Cost |
|---|---|---|
| `retrieval_hit_rate` | expected source appears in top-k | free |
| `context_precision` | fraction of retrieved chunks from an expected source (signal vs. noise) | free |
| `refusal_accuracy` | correct answer/refuse call on in- vs out-of-corpus Qs | free |
| `citation_coverage` | answered responses that carried a grounding citation | free |
| `faithfulness` | answer claims supported by context (LLM judge) | 1 judge call/Q |
| `answer_correctness` | matches the reference answer (LLM judge) | 1 judge call/Q |

The four free metrics gate **every commit** in CI; the LLM-judged ones run on a
subset or nightly. **Spot-check the judges against your own human grades before
trusting them.**

## Layer 5 — the agent, and proving it doesn't regress

`use_agent=True` plans (decompose multi-part questions → retrieve per
sub-question → dedup → synthesize). The discipline the scope calls out is
*proving the agent didn't make easy questions worse*: `tests/test_agent.py`
runs the full eval set with the agent on vs. off and asserts the easy metrics
don't drop, and that a multi-part query genuinely pulls from multiple documents.

## What's left to you (the parts that prove the skill)

1. **Pick a real, messy corpus** and **hand-write 15–30 labeled Q&A** (Layer 0).
   Nothing here can be evaluated without it.
2. **Run the grid, read the scores, iterate** — the progression table is the
   headline artifact.
3. **Write the failure analysis** — the 3–5 questions it still gets wrong and why.

## Design notes

- **`Config.hash` is the linchpin.** One frozen `Config` == one experiment; its
  hash keys every persisted eval run, so a score is always reproducible.
- **`build_pipeline(cfg)` is the only path** from config to a live system — the
  API and the eval runner share it, so they can't drift.
- **Grounded-or-nothing:** a citation whose quote isn't found verbatim in its
  chunk is dropped; an answer left with no citations becomes a refusal.
- **Prompt caching** is on for the (stable) system prompt to cut cost/latency.
```
