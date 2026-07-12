"""
Top-level orchestrator: raw input -> OptimizeResponse.

Pipeline
--------
1. normalize input (prompt | document | conversation)
2. analyze once (embeddings, relevance, duplicates, clusters, topics, features)
3. detect inefficiencies -> evidence
4. plan strategy (Task 3)
5. execute compression pipeline: rewrite -> dedup -> filter -> summarize
6. meaning guard: if similarity < floor, progressively disable lossy stages
7. assemble response (savings, strategy, evidence, features, per-technique breakdown)
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

from . import compression as C
from .config import THRESHOLDS
from .embeddings import EmbeddingProvider
from .metrics import content_recall, content_similarity
from .features import Analysis, analyze, cost_label
from .inefficiency import detect
from .io_formats import flatten, normalize
from .schemas import (
    InputType,
    OptimizeRequest,
    OptimizeResponse,
    TechniqueResult,
)
from .strategy import build_explanation, build_plan, primary_strategy
from .tokenization import get_tokenizer


class Optimizer:
    """Reusable optimizer (holds tokenizer/embedder caches)."""

    def __init__(self, model: str = "gpt-4o", prefer_transformer: bool = False):
        # prefer_transformer defaults False: without torch the ST/transformers import
        # is both unavailable and slow. TF-IDF is the fast, offline default.
        self.model = model
        self.embedder = EmbeddingProvider(prefer_transformer=prefer_transformer)

    # ------------------------------------------------------------------ #
    def optimize(self, req: OptimizeRequest) -> OptimizeResponse:
        t0 = time.time()
        model = req.model or self.model
        tokenizer = get_tokenizer(model)
        warnings: List[str] = []

        norm = normalize(
            text=req.text,
            messages=req.messages,
            input_type=req.input_type,
            query=req.query,
        )
        original_text = flatten(norm)
        orig_tokens = tokenizer.count(original_text)

        if orig_tokens == 0:
            return self._empty_response(tokenizer, self.embedder, t0)

        # Canonicalize the original for the meaning metric: rewriting (filler removal
        # + reversible verbose->concise swaps) is meaning-preserving by construction,
        # so comparing against the canonicalized original isolates genuinely *lossy*
        # operations (dedup / filter / summarize) instead of penalizing safe rewrites.
        canonical_original = C.rewrite_text(original_text)

        analysis = analyze(norm, tokenizer, self.embedder, model=model)
        evidence_list = detect(analysis)

        target = req.target_savings if req.target_savings is not None else THRESHOLDS.target_savings
        plan = build_plan(analysis, target_savings=target, aggressive=req.aggressive)
        guard_floor = (
            THRESHOLDS.meaning_similarity_floor - 0.15
            if req.aggressive
            else THRESHOLDS.meaning_similarity_floor
        )

        # execute with meaning guard: try full plan, then relax the lossy stages
        # (summarize first, then filter) until meaning is preserved. De-duplicated.
        candidate_toggles = [
            dict(summarize=plan.enable_summarize, filter=plan.enable_filter),
            dict(summarize=False, filter=plan.enable_filter),   # drop summarize
            dict(summarize=False, filter=False),                # drop filter too
        ]
        stage_toggles = []
        for t in candidate_toggles:
            if t not in stage_toggles:
                stage_toggles.append(t)

        # token budget that satisfies the savings target (drives adaptive summarize ratio).
        # Aim a few points past the target: protected/instruction segments are always kept,
        # so the compression stages systematically under-deliver against a raw target.
        aim = min(target + 6.0, 70.0)
        target_final_tokens = orig_tokens * (1.0 - aim / 100.0)

        best = None
        for toggle in stage_toggles:
            optimized_text, pipeline = self._run_pipeline(
                analysis, tokenizer, plan, toggle, target_final_tokens
            )
            similarity = content_similarity(canonical_original, optimized_text)
            best = (optimized_text, pipeline, similarity)
            if similarity >= guard_floor or not (toggle["summarize"] or toggle["filter"]):
                break

        optimized_text, pipeline, similarity = best
        opt_tokens = tokenizer.count(optimized_text)
        saved = orig_tokens - opt_tokens
        savings_pct = round(100.0 * saved / orig_tokens, 2) if orig_tokens else 0.0

        if savings_pct < 0:  # safety: never emit a larger prompt
            optimized_text = original_text
            opt_tokens = orig_tokens
            saved = 0
            savings_pct = 0.0
            pipeline = [t for t in pipeline if False]
            warnings.append("Optimization would have increased tokens; returned original.")

        strategy = primary_strategy(pipeline)
        if strategy == "Passthrough" and plan.recommend_chunking:
            strategy = "Chunking"

        strategies_applied = [t.name for t in pipeline if t.applied and t.savings_tokens > 0]
        if plan.recommend_chunking and "Chunking" not in strategies_applied:
            strategies_applied.append("Chunking")

        explanation = build_explanation(pipeline, plan, evidence_list, savings_pct, similarity)
        meaning_ok = similarity >= THRESHOLDS.meaning_preserved_threshold

        # trim feature payload for response (keep it informative but compact)
        features = dict(analysis.features)
        features["cost_label"] = cost_label(orig_tokens)

        evidence = {
            "inefficiencies": evidence_list,
            "inefficiency_types": [e["type"] for e in evidence_list],
            "num_inefficiency_types": len(evidence_list),
            "content_recall": content_recall(canonical_original, optimized_text),
            "chunk_plan": self._chunk_plan(analysis, tokenizer) if plan.recommend_chunking else None,
        }

        elapsed = time.time() - t0
        if elapsed > 3.0:
            warnings.append(f"Optimization took {elapsed:.2f}s (> 3s target).")

        return OptimizeResponse(
            optimized_prompt=optimized_text,
            token_savings=savings_pct,
            strategy=strategy,
            strategies_applied=strategies_applied,
            original_tokens=orig_tokens,
            optimized_tokens=opt_tokens,
            saved_tokens=saved,
            meaning_similarity=round(float(similarity), 4),
            meaning_preserved=bool(meaning_ok),
            explanation=explanation,
            evidence=evidence,
            features=features,
            pipeline=pipeline,
            elapsed_seconds=round(elapsed, 3),
            embedding_backend=analysis.embedding_backend,
            tokenizer=tokenizer.backend,
            warnings=warnings,
        )

    # ------------------------------------------------------------------ #
    def _run_pipeline(self, analysis: Analysis, tokenizer, plan, toggle, target_final_tokens=None):
        """Execute the enabled stages, returning (text, [TechniqueResult])."""
        indices = [s.index for s in analysis.segments]
        overrides: Dict[int, str] = {}
        pipeline: List[TechniqueResult] = []

        def count_now(idx, ov):
            return tokenizer.count(C.reconstruct(analysis, idx, ov))

        current_tokens = count_now(indices, overrides)

        # 1) rewrite (text-level, structure preserved)
        if plan.enable_rewrite:
            new_ov = dict(overrides)
            for i in indices:
                new_ov[i] = C.rewrite_text(analysis.segments[i].text)
            after = count_now(indices, new_ov)
            applied = after < current_tokens
            pipeline.append(
                self._tech("Rewrite", applied, current_tokens, after if applied else current_tokens,
                           plan.rationale.get("rewrite", ""))
            )
            if applied:
                overrides = new_ov
                current_tokens = after

        # 2) dedup (runs on post-rewrite text to catch rewrite-induced duplicates)
        if plan.enable_dedup:
            new_idx = C.dedup_segments(analysis, indices, overrides)
            after = count_now(new_idx, overrides)
            applied = after < current_tokens and len(new_idx) < len(indices)
            pipeline.append(
                self._tech("Deduplication", applied, current_tokens, after if applied else current_tokens,
                           plan.rationale.get("dedup", ""))
            )
            if applied:
                indices = new_idx
                current_tokens = after

        # 3) filter
        if toggle.get("filter"):
            new_idx = C.filter_segments(analysis, indices)
            after = count_now(new_idx, overrides)
            applied = after < current_tokens and len(new_idx) < len(indices)
            pipeline.append(
                self._tech("Filtering", applied, current_tokens, after if applied else current_tokens,
                           plan.rationale.get("filter", ""))
            )
            if applied:
                indices = new_idx
                current_tokens = after

        # 4) summarize (adaptive ratio: keep just enough to hit the savings target)
        if toggle.get("summarize"):
            if target_final_tokens and current_tokens > 0:
                desired_keep = target_final_tokens / current_tokens
                ratio = min(0.85, max(plan.summarize_floor_ratio, desired_keep))
            else:
                ratio = plan.summarize_ratio
            new_idx = C.summarize_segments(analysis, indices, tokenizer, ratio)
            after = count_now(new_idx, overrides)
            applied = after < current_tokens and len(new_idx) < len(indices)
            pipeline.append(
                self._tech("Summarization", applied, current_tokens, after if applied else current_tokens,
                           plan.rationale.get("summarize", ""))
            )
            if applied:
                indices = new_idx
                current_tokens = after

        text = C.reconstruct(analysis, indices, overrides)
        return text, pipeline

    @staticmethod
    def _tech(name, applied, before, after, note) -> TechniqueResult:
        saved = max(0, before - after)
        pct = round(100.0 * saved / before, 2) if before else 0.0
        return TechniqueResult(
            name=name,
            applied=applied,
            tokens_before=before,
            tokens_after=after,
            savings_tokens=saved,
            savings_pct=pct,
            note=note,
        )

    @staticmethod
    def _chunk_plan(analysis: Analysis, tokenizer) -> List[dict]:
        chunks = C.chunk_text(analysis.norm.raw_text, tokenizer)
        return [
            {"index": i, "tokens": c["tokens"], "boundary_quality": c["boundary_quality"],
             "preview": c["text"][:120]}
            for i, c in enumerate(chunks)
        ]

    def _empty_response(self, tokenizer, embedder, t0) -> OptimizeResponse:
        return OptimizeResponse(
            optimized_prompt="",
            token_savings=0.0,
            strategy="Passthrough",
            original_tokens=0,
            optimized_tokens=0,
            saved_tokens=0,
            meaning_similarity=1.0,
            meaning_preserved=True,
            explanation="Empty input.",
            elapsed_seconds=round(time.time() - t0, 3),
            embedding_backend=embedder.backend,
            tokenizer=tokenizer.backend,
        )


# --------------------------------------------------------------------------- #
# Module-level convenience
# --------------------------------------------------------------------------- #
_DEFAULT: Optional[Optimizer] = None


def _default_optimizer() -> Optimizer:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Optimizer()
    return _DEFAULT


def optimize(
    text: str = None,
    *,
    messages: List[Dict[str, str]] = None,
    input_type: str = "prompt",
    model: str = "gpt-4o",
    query: str = None,
    target_savings: float = None,
    aggressive: bool = False,
) -> OptimizeResponse:
    """One-shot functional API mirroring the FastAPI endpoint."""
    req = OptimizeRequest(
        text=text,
        messages=messages,
        input_type=InputType(input_type) if isinstance(input_type, str) else input_type,
        model=model,
        query=query,
        target_savings=target_savings,
        aggressive=aggressive,
    )
    return _default_optimizer().optimize(req)
