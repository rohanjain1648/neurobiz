"""
Strategy generator (assignment Task 3).

Given the analysis + detected inefficiencies, decide *which* compression methods
to apply, in what order, and produce a human-readable explanation with estimated
token-savings per technique.

Order rationale (cheapest/safest first, lossy last):
    rewrite -> deduplication -> relevance filtering -> summarization
Chunking is recommended (not token-reducing itself) when the input risks
truncation against the target model's context window.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .config import THRESHOLDS
from .features import Analysis
from .schemas import InputType


@dataclass
class Plan:
    enable_rewrite: bool = True
    enable_dedup: bool = False
    enable_filter: bool = False
    enable_summarize: bool = False
    recommend_chunking: bool = False
    summarize_ratio: float = THRESHOLDS.summarize_target_ratio
    summarize_floor_ratio: float = 0.40   # most aggressive keep-ratio allowed
    rationale: Dict[str, str] = field(default_factory=dict)


# canonical strategy labels
LABELS = {
    "rewrite": "Rewrite",
    "dedup": "Deduplication",
    "filter": "Filtering",
    "summarize": "Summarization",
    "chunk": "Chunking",
}


def build_plan(analysis: Analysis, target_savings: float, aggressive: bool) -> Plan:
    f = analysis.features
    plan = Plan()
    tokens = f["raw_token_count"]
    has_query = analysis.norm.has_query and len(analysis.norm.query.split()) >= 2

    # --- rewrite: almost always safe; justify when verbosity present --- #
    if (
        f["token_density"] < THRESHOLDS.token_density_low
        or f["stopword_ratio"] >= THRESHOLDS.stopword_ratio_high
        or f["repetition_score"] >= THRESHOLDS.repetition_high
    ):
        plan.rationale["rewrite"] = (
            "Verbose/low-density phrasing detected — remove filler & tighten wording."
        )
    else:
        plan.rationale["rewrite"] = "Apply safe wording tightening (filler/whitespace)."

    # --- dedup (always safe; catches original + rewrite-induced duplicates) --- #
    plan.enable_dedup = True
    if f["redundant_segments"] > 0:
        plan.rationale["dedup"] = (
            f"{f['redundant_segments']} duplicate/near-duplicate segment(s) "
            f"(~{f['redundant_tokens']} tokens) can be removed."
        )
    else:
        plan.rationale["dedup"] = "Remove any exact duplicate lines."

    # --- relevance filtering --- #
    if f["low_relevance_segments"] > 0 and has_query and tokens > 120:
        plan.enable_filter = True
        plan.rationale["filter"] = (
            f"{f['low_relevance_segments']} low-relevance segment(s) "
            f"(~{f['low_relevance_tokens']} tokens) weakly related to the task."
        )

    # --- summarization --- #
    # Engage on documents (the summarization target) and any longer multi-sentence
    # input. The *ratio* is computed adaptively by the optimizer to hit the savings
    # target with the least loss (bounded by the meaning guard).
    long_enough = tokens > 120 and f["num_segments"] >= THRESHOLDS.summarize_min_sentences
    is_doc = analysis.norm.input_type == InputType.document
    if long_enough and (is_doc or tokens > 350 or f["num_segments"] >= 8):
        plan.enable_summarize = True
        plan.summarize_floor_ratio = 0.30 if (aggressive or target_savings >= 55) else 0.40
        plan.rationale["summarize"] = (
            "Long, information-dense text — extractive summarization keeps the "
            "most central sentences (ratio tuned to the savings target)."
        )

    # --- chunking recommendation --- #
    if f["truncation_risk"] or f["context_utilization"] >= 0.85:
        plan.recommend_chunking = True
        plan.rationale["chunk"] = (
            f"Input uses {f['context_utilization']*100:.0f}% of the context window; "
            f"split into {max(f['num_chunks_512'],1)} sentence-aware chunks for RAG/streaming."
        )

    return plan


def primary_strategy(pipeline: List) -> str:
    """Pick the headline strategy = applied technique with the largest savings."""
    applied = [t for t in pipeline if t.applied and t.savings_tokens > 0]
    if not applied:
        return "Passthrough"
    best = max(applied, key=lambda t: t.savings_tokens)
    return best.name


def build_explanation(
    pipeline: List,
    plan: Plan,
    evidence: List[dict],
    total_savings_pct: float,
    meaning_similarity: float,
) -> str:
    lines: List[str] = []
    applied = [t for t in pipeline if t.applied and t.savings_tokens > 0]
    if applied:
        techniques = ", ".join(f"{t.name} (-{t.savings_pct:.0f}%)" for t in applied)
        lines.append(f"Applied {len(applied)} technique(s): {techniques}.")
    else:
        lines.append("Input already efficient — no lossy compression applied.")

    if evidence:
        top = evidence[0]
        lines.append(f"Primary inefficiency: {top['type']} ({top['severity']}). {top['detail']}")

    lines.append(
        f"Total reduction {total_savings_pct:.0f}% with meaning similarity "
        f"{meaning_similarity:.2f} (1.0 = identical meaning)."
    )
    if plan.recommend_chunking:
        lines.append("Recommendation: " + plan.rationale.get("chunk", "chunk for context-window safety."))
    return " ".join(lines)
