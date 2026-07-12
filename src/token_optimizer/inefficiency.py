"""
Inefficiency detection -> structured `evidence`.

Each detector inspects the shared `Analysis` and, if its pattern is present,
emits an evidence entry with a machine-readable metric and a human explanation.
The success criteria require highlighting >= 3 inefficiency types; this module
can surface up to eight, each independently.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .config import THRESHOLDS
from .features import Analysis


def _entry(kind: str, severity: str, metric: Any, detail: str, examples: List[str] = None) -> Dict[str, Any]:
    return {
        "type": kind,
        "severity": severity,
        "metric": metric,
        "detail": detail,
        "examples": examples or [],
    }


def _severity(value: float, low: float, high: float) -> str:
    if value >= high:
        return "high"
    if value >= low:
        return "medium"
    return "low"


def detect(analysis: Analysis) -> List[Dict[str, Any]]:
    f = analysis.features
    segs = analysis.segments
    ev: List[Dict[str, Any]] = []

    # 1) Semantic redundancy / duplication
    if f["redundant_segments"] > 0:
        dup_examples = [s.text for s in segs if s.is_duplicate][:3]
        ev.append(
            _entry(
                "redundancy",
                _severity(f["redundancy_ratio"], 0.05, 0.20),
                {
                    "redundant_segments": f["redundant_segments"],
                    "redundant_tokens": f["redundant_tokens"],
                    "redundancy_ratio": f["redundancy_ratio"],
                },
                f"{f['redundant_segments']} segment(s) duplicate earlier content "
                f"(~{f['redundant_tokens']} tokens, {f['redundancy_ratio']*100:.1f}% of input).",
                dup_examples,
            )
        )

    # 2) Verbosity / filler (politeness padding, verbose phrasing, low density)
    filler = f.get("filler_phrase_count", 0) + f.get("verbose_phrase_count", 0)
    if filler > 0 or (f["token_density"] and f["token_density"] < THRESHOLDS.token_density_low):
        ev.append(
            _entry(
                "verbosity",
                _severity(f.get("verbosity_score", 0.0), 0.3, 1.0),
                {
                    "filler_phrase_count": f.get("filler_phrase_count", 0),
                    "verbose_phrase_count": f.get("verbose_phrase_count", 0),
                    "token_density": f["token_density"],
                },
                f"{filler} filler/verbose phrase(s) detected (e.g. politeness padding, "
                f"'due to the fact that'); rewriting compresses these losslessly.",
            )
        )

    # 3) High stopword ratio
    if f["stopword_ratio"] >= THRESHOLDS.stopword_ratio_high:
        ev.append(
            _entry(
                "high_stopword_ratio",
                _severity(f["stopword_ratio"], THRESHOLDS.stopword_ratio_high, 0.7),
                {"stopword_ratio": f["stopword_ratio"]},
                f"{f['stopword_ratio']*100:.0f}% of words are stopwords — a sign of "
                f"low information density.",
            )
        )

    # 4) N-gram repetition
    if f["repetition_score"] >= THRESHOLDS.repetition_high:
        ev.append(
            _entry(
                "repetition",
                _severity(f["repetition_score"], THRESHOLDS.repetition_high, 0.4),
                {"repetition_score": f["repetition_score"]},
                f"Repeated word sequences detected (repetition score "
                f"{f['repetition_score']:.2f}); repeated spans can be collapsed.",
            )
        )

    # 5) Long-tail / low-relevance context (only meaningful with a real task/query)
    if f["low_relevance_segments"] > 0 and analysis.norm.has_query:
        tail_examples = [
            s.text for s in segs if s.relevance < THRESHOLDS.long_tail_relevance
        ][:3]
        ev.append(
            _entry(
                "low_relevance_context",
                _severity(
                    f["low_relevance_tokens"] / max(f["raw_token_count"], 1), 0.05, 0.25
                ),
                {
                    "low_relevance_segments": f["low_relevance_segments"],
                    "low_relevance_tokens": f["low_relevance_tokens"],
                    "mean_context_relevance": f["mean_context_relevance"],
                },
                f"{f['low_relevance_segments']} segment(s) (~{f['low_relevance_tokens']} "
                f"tokens) have low relevance to the task and can be filtered.",
                tail_examples,
            )
        )

    # 6) Structural imbalance (one role dominates the budget)
    frac = f.get("role_token_fraction", {})
    if frac:
        dominant_role, dominant_frac = max(frac.items(), key=lambda kv: kv[1])
        if dominant_frac >= 0.85 and f["raw_token_count"] > 300 and len(frac) > 1:
            ev.append(
                _entry(
                    "structural_imbalance",
                    "low",
                    {"dominant_role": dominant_role, "fraction": round(dominant_frac, 3)},
                    f"The '{dominant_role}' role consumes {dominant_frac*100:.0f}% of tokens; "
                    f"consider moving stable context to a cached system prompt.",
                )
            )

    # 7) Truncation risk / context-window pressure
    if f["truncation_risk"] or f["context_utilization"] >= 0.9:
        ev.append(
            _entry(
                "truncation_risk",
                "high" if f["truncation_risk"] else "medium",
                {
                    "context_utilization": f["context_utilization"],
                    "context_window": f["context_window"],
                    "raw_token_count": f["raw_token_count"],
                },
                f"Input uses {f['context_utilization']*100:.0f}% of the {f['context_window']}-token "
                f"window; compression reduces truncation risk.",
            )
        )

    # 8) Over-chunking / poor chunk boundaries
    if f["num_chunks_512"] > 1 and f["chunk_boundary_quality"] < 0.9:
        ev.append(
            _entry(
                "poor_chunk_boundaries",
                "low",
                {
                    "num_chunks": f["num_chunks_512"],
                    "chunk_boundary_quality": f["chunk_boundary_quality"],
                },
                f"Some chunk breaks fall mid-sentence (boundary quality "
                f"{f['chunk_boundary_quality']}); sentence-aware chunking improves coherence.",
            )
        )

    # 9) Long-form summarizable exposition (multi-sentence passages whose lower-
    #    centrality sentences can be dropped by extractive summarization)
    if f["num_segments"] >= 8 and f["raw_token_count"] >= 120:
        ev.append(
            _entry(
                "summarizable_context",
                _severity(f["num_segments"] / 20.0, 0.4, 0.9),
                {
                    "num_segments": f["num_segments"],
                    "raw_token_count": f["raw_token_count"],
                    "num_topics": f["num_topics"],
                },
                f"Long passage ({f['num_segments']} sentences / {f['raw_token_count']} "
                f"tokens across {f['num_topics']} topic(s)); extractive summarization can "
                f"keep the most central sentences.",
            )
        )

    # order by severity then metric
    sev_rank = {"high": 0, "medium": 1, "low": 2}
    ev.sort(key=lambda e: sev_rank.get(e["severity"], 3))
    return ev
