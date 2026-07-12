"""
FastAPI microservice (assignment Task 4).

Endpoints
---------
POST /llm/optimize   -> optimize a prompt / document / conversation
POST /llm/analyze    -> features + inefficiencies only (no rewriting)
GET  /health         -> liveness + backend info
GET  /               -> service metadata

Run:
    uvicorn token_optimizer.api:app --reload
or:
    python -m token_optimizer.api
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import __version__
from .embeddings import EmbeddingProvider
from .features import analyze, cost_label
from .inefficiency import detect
from .io_formats import flatten, normalize
from .optimizer import Optimizer
from .schemas import OptimizeRequest, OptimizeResponse
from .tokenization import get_tokenizer

app = FastAPI(
    title="LLM Token Optimization & Context Efficiency Pipeline",
    description=(
        "Optimizes token usage for LLM prompts, documents, and conversations via "
        "rewriting, deduplication, relevance filtering, and extractive summarization. "
        "Runs fully offline (no API keys)."
    ),
    version=__version__,
)

# A single reusable optimizer (caches tokenizer + embedder backends).
_optimizer = Optimizer()


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "service": "llm-token-optimizer",
        "version": __version__,
        "endpoints": ["/llm/optimize", "/llm/analyze", "/health", "/docs"],
        "embedding_backend": _optimizer.embedder.backend,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    tok = get_tokenizer(_optimizer.model)
    return {
        "status": "ok",
        "tokenizer": tok.backend,
        "embedding_backend": _optimizer.embedder.backend,
        "version": __version__,
    }


@app.post("/llm/optimize", response_model=OptimizeResponse)
def optimize_endpoint(req: OptimizeRequest) -> OptimizeResponse:
    if not req.text and not req.messages:
        raise HTTPException(status_code=422, detail="Provide either `text` or `messages`.")
    try:
        return _optimizer.optimize(req)
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"Optimization failed: {exc}") from exc


class AnalyzeResponse(BaseModel):
    input_type: str
    original_tokens: int
    cost_label: str
    features: Dict[str, Any]
    inefficiencies: list
    inefficiency_types: list
    tokenizer: str
    embedding_backend: str


@app.post("/llm/analyze", response_model=AnalyzeResponse)
def analyze_endpoint(req: OptimizeRequest) -> AnalyzeResponse:
    if not req.text and not req.messages:
        raise HTTPException(status_code=422, detail="Provide either `text` or `messages`.")
    tokenizer = get_tokenizer(req.model or _optimizer.model)
    norm = normalize(
        text=req.text, messages=req.messages, input_type=req.input_type, query=req.query
    )
    original_text = flatten(norm)
    analysis = analyze(norm, tokenizer, _optimizer.embedder, model=req.model or _optimizer.model)
    ev = detect(analysis)
    return AnalyzeResponse(
        input_type=norm.input_type.value,
        original_tokens=tokenizer.count(original_text),
        cost_label=cost_label(tokenizer.count(original_text)),
        features=analysis.features,
        inefficiencies=ev,
        inefficiency_types=[e["type"] for e in ev],
        tokenizer=tokenizer.backend,
        embedding_backend=analysis.embedding_backend,
    )


def main():  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":  # pragma: no cover
    main()
