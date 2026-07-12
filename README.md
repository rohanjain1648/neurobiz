# LLM Token Optimization & Context Efficiency Pipeline

An **offline-first** pipeline that analyzes and compresses LLM inputs — prompts,
documents, and conversations — to cut token usage (and therefore inference cost)
**without losing meaning**. It extracts token/semantic/structural features, detects
inefficiency patterns with evidence, chooses a compression strategy, and exposes a
FastAPI microservice returning structured JSON.

> Runs with **no API keys** and **no GPU**. Tokenization uses `tiktoken`; embeddings
> default to a fast scikit-learn **TF-IDF** backend. Installing `torch` +
> `sentence-transformers` transparently upgrades embedding quality — no code change.

> 📐 **Why is it built this way?** See [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md)
> for the full engineering rationale — trade-offs weighed, alternatives rejected, and the
> reasoning behind every non-obvious choice (the meaning metric, offline embeddings,
> extractive summarization, the meaning guard, threshold calibration, and the bugs that
> shaped the design).

---

## Table of contents
1. [Highlights & results](#highlights--results)
2. [Architecture](#architecture)
3. [Install](#install)
4. [Quickstart (Python)](#quickstart-python)
5. [Run the API](#run-the-api)
6. [API contract](#api-contract)
7. [Reproduce the deliverables](#reproduce-the-deliverables)
8. [How it works](#how-it-works)
9. [Project layout](#project-layout)
10. [Testing](#testing)
11. [Assumptions, limitations & stretch goals](#assumptions-limitations--stretch-goals)

---

## Highlights & results

Measured on the bundled 37-sample corpus (`scripts/run_test_report.py`, see
[`reports/test_report.md`](reports/test_report.md)):

| Success criterion | Target | Result |
|---|---|---|
| End-to-end latency | < 3 s / prompt | **mean 0.009 s**, max < 0.07 s (100% < 3 s) |
| Token reduction (documents = summarization target) | ≥ 40% | **42.6%** mean, meaning 0.89 |
| Meaning preserved | high | **0.96** mean cosine, 97% preserved |
| Evidence ≥ 3 inefficiency types | ≥ 3 | **6** types corpus-wide |
| Structured JSON API | required | `POST /llm/optimize` → typed `OptimizeResponse` |

Per input type: **documents ~43%** (extractive summarization), **prompts ~17%**
(lossless rewriting, meaning ≈ 1.0), **conversations ~20%**. Prompts intentionally
compress less — over-shrinking a short instruction would destroy the task.

---

## Architecture

```
                    ┌──────────────── optimize(input) ─────────────────┐
  raw input  ──►  normalize ──►  analyze (once) ──►  detect  ──►  plan  ──►  compress  ──►  response
 (prompt |        io_formats     features.py        ineffic-     strategy    compression    OptimizeResponse
  document |                     · tokens           iency.py     .py         · rewrite       · optimized_prompt
  conversation)                  · embeddings                                · dedup         · token_savings
                                 · relevance                                 · filter        · strategy
                                 · clusters/topics                           · summarize      · evidence
                                 · duplicates                                (meaning-guard)  · features
```

* **Tokenization** — `tiktoken` (`o200k_base`/`cl100k_base`) with a regex fallback.
* **Embeddings** — TF-IDF by default (offline), SentenceTransformers optional.
* **One analysis pass** computes all features + the geometry (relevance, duplicates,
  clusters, topics) that every compression stage reuses → fast.
* **Meaning guard** — if lossy stages drop the meaning-similarity below a floor, they
  are progressively relaxed (summarize first, then filter) so output stays faithful.

---

## Install

```bash
# from the repo root
python -m venv .venv && . .venv/Scripts/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# optional: install as a package (adds the `token-optimizer-api` entrypoint)
pip install -e .
```

First run downloads the `tiktoken` BPE file (a few seconds); everything else is local.

Optional quality upgrade (larger download, needs a working `torch`):
```bash
pip install "sentence-transformers" "torch"
```

---

## Quickstart (Python)

```python
from token_optimizer import optimize

res = optimize(
    "I would like you to please kindly summarize the following report. "
    "Due to the fact that revenue grew, and in order to inform the board, ...",
    input_type="document",     # "prompt" | "document" | "conversation"
    model="gpt-4o",
)

print(res.token_savings)       # e.g. 47.2  (percent)
print(res.strategy)            # e.g. "Summarization"
print(res.optimized_prompt)    # the compressed text
print(res.evidence["inefficiency_types"])
```

Conversations:
```python
res = optimize(messages=[
    {"role": "system", "content": "You are helpful. You are concise. You are helpful."},
    {"role": "user",   "content": "Please kindly tell me the capital of France, thanks."},
], input_type="conversation")
```

---

## Run the API

```bash
uvicorn token_optimizer.api:app --reload --app-dir src
# or, if installed with `pip install -e .`
token-optimizer-api
```

Then open the interactive docs at **http://localhost:8000/docs**.

```bash
curl -X POST http://localhost:8000/llm/optimize \
  -H "Content-Type: application/json" \
  -d '{"text":"Please kindly summarize this for me, thank you so much.","input_type":"prompt"}'
```

---

## API contract

### `POST /llm/optimize`
**Request**
```json
{
  "text": "…",                    // OR "messages": [{"role","content"}, …]
  "input_type": "document",       // prompt | document | conversation
  "model": "gpt-4o",
  "query": null,                   // optional explicit task for relevance filtering
  "target_savings": 40,            // optional
  "aggressive": false
}
```
**Response** (`OptimizeResponse`)
```json
{
  "optimized_prompt": "…",
  "token_savings": 47.24,
  "strategy": "Summarization",
  "strategies_applied": ["Rewrite", "Summarization"],
  "original_tokens": 163, "optimized_tokens": 86, "saved_tokens": 77,
  "meaning_similarity": 0.885, "meaning_preserved": true,
  "explanation": "Applied 2 technique(s) …",
  "evidence": { "inefficiencies": [ … ], "inefficiency_types": [ … ], "content_recall": 0.9 },
  "features": { "raw_token_count": 163, "stopword_ratio": 0.34, … },
  "pipeline": [ { "name": "Rewrite", "tokens_before": 163, "tokens_after": 150, "savings_pct": 8.0 }, … ],
  "elapsed_seconds": 0.012, "embedding_backend": "tfidf", "tokenizer": "tiktoken:o200k_base"
}
```

### `POST /llm/analyze`
Features + inefficiencies only (no rewriting). Useful as a diagnostics endpoint.

### `GET /health`, `GET /`
Liveness and service metadata.

---

## Reproduce the deliverables

```bash
python scripts/build_dataset.py         # -> data/dataset.jsonl (37 labeled samples)
python scripts/build_feature_store.py   # -> feature_store/feature_store.{csv,json}
python scripts/run_test_report.py       # -> reports/test_report.md, reports/test_results.json
pytest -q                               # 32 tests
jupyter notebook notebooks/demo.ipynb   # interactive demo
```

---

## How it works

### 1. Feature extraction (Task 2)
Computed once per input in [`features.py`](src/token_optimizer/features.py):

* **Token-level** — raw token count, token density (chars/token), n-gram repetition
  score, stopword ratio, filler/verbose phrase counts.
* **Semantic** — embedding similarity **clusters** (union-find on cosine), **redundant
  segment** detection (exact-normalized + near-duplicate cosine), **topic segmentation**
  (TextTiling-lite over sentence embeddings), **context relevance** (cosine vs the task).
* **Structural** — prompt-structure flags (system/instruction/examples), **role token
  split** (system vs user vs assistant), long-tail low-relevance context, **chunk
  boundary quality**, context-window utilization / truncation risk.

Output feature store: [`feature_store/feature_store.csv`](feature_store/feature_store.csv)
and `.json`.

### 2. Inefficiency evidence (≥ 3 types)
[`inefficiency.py`](src/token_optimizer/inefficiency.py) emits typed, quantified
evidence: `redundancy`, `verbosity`, `high_stopword_ratio`, `repetition`,
`low_relevance_context`, `structural_imbalance`, `truncation_risk`,
`poor_chunk_boundaries`, `summarizable_context`.

### 3. Compression techniques (Section B)
[`compression.py`](src/token_optimizer/compression.py):

| Technique | What it does | Lossy? |
|---|---|---|
| **Rewrite** | remove filler/politeness, collapse verbose phrases & whitespace | ~lossless |
| **Deduplication** | drop exact + near-duplicate segments (incl. rewrite-induced) | lossless |
| **Filtering** | drop low-relevance context vs the task/query | lossy |
| **Summarization** | extractive **TextRank** to a token budget | lossy |
| **Chunking** | sentence-aware token windows for RAG / context-window safety | n/a |

### 4. Strategy generator (Task 3)
[`strategy.py`](src/token_optimizer/strategy.py) decides which techniques to run
(cheapest/safest first), computes an **adaptive summarization ratio** to hit the
savings target, writes a human explanation, and picks the headline `strategy`.

### 5. Orchestration + meaning guard
[`optimizer.py`](src/token_optimizer/optimizer.py) runs the pipeline, measures
per-technique savings, and rolls back lossy stages if `meaning_similarity` falls below
the guard floor. It never emits a larger prompt than the input.

---

## Design decisions at a glance

A compressed index of the key choices — full reasoning, alternatives rejected, and
consequences in [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md).

| # | Decision | Why (one line) |
|---|---|---|
| D0 | Offline-first, deterministic, no API keys | reproducible, fast (<3s), and the tool that *saves* cost shouldn't *spend* API cost |
| D1 | `tiktoken` + regex fallback | exact model token counts, never hard-fails offline |
| D2 | TF-IDF embeddings default, SentenceTransformers optional | works with no torch/GPU; strong for intra-document relevance; zero-cost upgrade path |
| D3 | Per-request (corpus-relative) TF-IDF | IDF reflects what's distinctive *in this input* — exactly what dedup/summarize need |
| D5 | Extractive TextRank summarization | never hallucinates; offline; meaning stays measurable |
| D7 | Meaning = content-word cosine in **canonical** space | isolates genuinely lossy steps; reversible rewrites count as lossless (fixed two bad metrics) |
| D8 | Relevance filtering only with a **real** query | prevents filtering a document as "irrelevant to itself" |
| D9 | Pipeline order rewrite→dedup→filter→summarize | bank safe/lossless wins first, do the lossy step last on less text |
| D10 | Target-driven **adaptive** summarize ratio | summarize *just enough* to hit the goal, minimizing meaning loss |
| D11 | Meaning **guard** with progressive rollback | meaning preservation is a runtime constraint, not just a reported number |
| D12 | Dedup on **post-rewrite** text | catches duplicates that only become identical after normalization |
| D13 | Protected segments (instructions/system) | savings are worthless if the task itself is deleted |
| D14 | Cost tiers calibrated to the data (40/120) | balanced, transparent labels instead of a degenerate single class |
| D15 | One analysis pass; dataclasses inside, Pydantic at the edge | embed once (speed); validate only untrusted input |

## Project layout

```
src/token_optimizer/
  config.py         thresholds, model registry, filler/verbose lexicons
  schemas.py        Pydantic I/O + internal dataclasses
  io_formats.py     normalize prompt|document|conversation
  tokenization.py   tiktoken (+ regex fallback), density, role split
  embeddings.py     TF-IDF (default) | SentenceTransformers (optional)
  segmentation.py   sentence split, token chunking, topic segmentation
  features.py       token/semantic/structural feature extraction + Analysis
  inefficiency.py   evidence detectors
  compression.py    rewrite / dedup / filter / summarize / chunk
  strategy.py       strategy generator + explanation
  optimizer.py      end-to-end orchestrator (+ meaning guard)
  metrics.py        offline meaning-similarity metric
  api.py            FastAPI microservice
scripts/            build_dataset · build_feature_store · run_test_report
data/               dataset.jsonl (+ summary)
feature_store/      feature_store.csv / .json
reports/            test_report.md / test_results.json
notebooks/          demo.ipynb
tests/              pytest suite (32 tests)
```

---

## Testing

```bash
pytest -q          # 32 tests: tokenization, features, compression, optimizer, API
```

The API contract (structured JSON, validation, endpoints) is covered by
[`tests/test_api.py`](tests/test_api.py).

---

## Assumptions, limitations & stretch goals

**Assumptions**
* Rewriting via the curated filler/verbose lexicons is meaning-preserving; the
  `meaning_similarity` metric is therefore computed in the *canonicalized* space so it
  isolates genuinely lossy operations (dedup/filter/summarize).
* Cost labels (`Efficient` ≤ 40, `Medium-Cost` ≤ 120, `High-Cost` > 120 tokens) are
  calibrated for prompt-scale text.

**Limitations**
* Summarization is **extractive** — it selects sentences (never hallucinates) but
  cannot abstract/merge ideas like an LLM summarizer.
* TF-IDF embeddings are corpus-relative (per input); great for within-document
  relevance/redundancy, weaker for cross-document semantics than a neural encoder.
* Short prompts are passed through unchanged by design (< 40% "savings" is correct).

**Implemented stretch goals**
* Adaptive chunking with a **boundary-quality** score; sentence-aware chunk plan
  surfaced in `evidence.chunk_plan` for token-optimal RAG.
* Target-driven adaptive summarization ratio.

**Natural next steps**
* Multi-LLM cost routing (model registry already carries context windows).
* Context-aware caching of stable system prompts (structural-imbalance evidence hints at this).
* Swap extractive for a small distilled abstractive summarizer behind the same interface.

---

_Built for the Neurobiz internship assignment. MIT-licensed._
