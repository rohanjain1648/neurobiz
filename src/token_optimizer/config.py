"""
Central configuration: model context windows, tokenizer encodings, thresholds,
and the lexicons used by the rule-based rewrite engine.

All tunable knobs live here so the rest of the pipeline stays declarative.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


# --------------------------------------------------------------------------- #
# Model / tokenizer registry
# --------------------------------------------------------------------------- #
# Maps a friendly model name -> (tiktoken encoding, context window in tokens).
# Context windows are the *total* window (prompt + completion) for reference when
# estimating truncation risk. Values are approximate and only used as heuristics.
MODEL_REGISTRY: Dict[str, Tuple[str, int]] = {
    "gpt-4o":            ("o200k_base", 128_000),
    "gpt-4o-mini":       ("o200k_base", 128_000),
    "gpt-4-turbo":       ("cl100k_base", 128_000),
    "gpt-4":             ("cl100k_base", 8_192),
    "gpt-3.5-turbo":     ("cl100k_base", 16_385),
    "claude-3.5":        ("cl100k_base", 200_000),   # approx via cl100k
    "llama-3":           ("cl100k_base", 8_192),     # approx via cl100k
    "text-embedding-3":  ("cl100k_base", 8_191),
}

DEFAULT_MODEL = "gpt-4o"
FALLBACK_ENCODING = "cl100k_base"


# --------------------------------------------------------------------------- #
# Cost labelling thresholds (used for dataset labelling & reporting)
# --------------------------------------------------------------------------- #
# Cost tiers are assigned from raw token count. These are deliberately simple &
# transparent so the labels are reproducible. Calibrated for prompt-scale text
# (a single request), not full 100k-token contexts.
COST_TIERS: List[Tuple[str, int]] = [
    ("Efficient", 40),       # <= 40 tokens   (tight, single-intent prompts)
    ("Medium-Cost", 120),    # <= 120 tokens  (verbose prompts / short contexts)
    ("High-Cost", 10**12),   # > 120 tokens   (long docs, redundant contexts)
]


@dataclass
class Thresholds:
    """Tunable decision thresholds for analysis & strategy selection."""

    # --- redundancy / dedup ---
    near_duplicate_cosine: float = 0.88      # >= => treat as semantic duplicate
    exact_dup_after_normalize: bool = True

    # --- relevance filtering ---
    relevance_min_cosine: float = 0.12       # segments below this vs query are droppable
    relevance_keep_top_p: float = 0.80       # keep segments covering this cumulative relevance

    # --- summarization ---
    summarize_target_ratio: float = 0.45     # keep ~45% of sentences by default
    summarize_min_sentences: int = 3         # never summarize docs shorter than this

    # --- topic segmentation (TextTiling-lite) ---
    topic_window: int = 2                    # sentences per side for depth scoring
    topic_depth_threshold: float = 0.30      # depth score to mark a boundary

    # --- structural ---
    long_tail_relevance: float = 0.10        # tail segments below this = long-tail context
    stopword_ratio_high: float = 0.55        # above => "high stopword" inefficiency
    repetition_high: float = 0.12            # n-gram repetition score above => flag
    token_density_low: float = 2.8           # chars/token below => padded / low-density

    # --- strategy gating ---
    min_savings_to_apply: float = 3.0        # ignore techniques saving < this %
    target_savings: float = 40.0             # success-criteria target
    meaning_similarity_floor: float = 0.60   # rollback guard: below => too lossy, relax
    meaning_preserved_threshold: float = 0.72  # report meaning_preserved=True at/above this

    # --- chunking ---
    chunk_max_tokens: int = 512
    chunk_overlap_tokens: int = 48


THRESHOLDS = Thresholds()


# --------------------------------------------------------------------------- #
# Rewrite engine lexicons
# --------------------------------------------------------------------------- #
# Filler / politeness phrases that add tokens without changing task semantics.
# Order matters (longest / most specific first). Matched case-insensitively as
# whole phrases with surrounding-whitespace normalization.
FILLER_PHRASES: List[str] = [
    "i would like you to please",
    "i would like you to",
    "i would really appreciate it if you could",
    "i was wondering if you could",
    "could you please kindly",
    "could you please",
    "would you please",
    "please kindly",
    "if it's not too much trouble",
    "if you don't mind",
    "at your earliest convenience",
    "as an ai language model",
    "as an ai model",
    "as a large language model",
    "i want you to act as",
    "please note that",
    "it is important to note that",
    "it should be noted that",
    "needless to say",
    "for what it's worth",
    "just to be clear",
    "to be honest",
    "basically",
    "essentially",
    "actually",
    "really",
    "very",
    "kindly",
    "please",
]

# Verbose multi-word phrases -> concise equivalents. Applied case-insensitively;
# capitalization of the first letter is preserved by the rewriter.
VERBOSE_REPLACEMENTS: Dict[str, str] = {
    "in order to": "to",
    "in order for": "for",
    "due to the fact that": "because",
    "owing to the fact that": "because",
    "for the reason that": "because",
    "in spite of the fact that": "although",
    "despite the fact that": "although",
    "in the event that": "if",
    "in the event of": "if",
    "on the off chance that": "if",
    "at this point in time": "now",
    "at the present time": "now",
    "at this moment in time": "now",
    "in the near future": "soon",
    "a large number of": "many",
    "a great deal of": "much",
    "the majority of": "most",
    "a sufficient amount of": "enough",
    "in the process of": "",
    "with regard to": "about",
    "with reference to": "about",
    "in reference to": "about",
    "in relation to": "about",
    "in terms of": "for",
    "for the purpose of": "to",
    "in the case of": "for",
    "make a decision": "decide",
    "come to a conclusion": "conclude",
    "give consideration to": "consider",
    "take into consideration": "consider",
    "has the ability to": "can",
    "have the ability to": "can",
    "is able to": "can",
    "are able to": "can",
    "it is possible that": "maybe",
    "there is a possibility that": "maybe",
    "in a timely manner": "promptly",
    "on a regular basis": "regularly",
    "in the majority of cases": "usually",
    "a number of": "several",
    "each and every": "each",
    "first and foremost": "first",
    "end result": "result",
    "final outcome": "outcome",
    "past history": "history",
    "close proximity": "proximity",
    "completely eliminate": "eliminate",
    "absolutely essential": "essential",
    "advance planning": "planning",
    "brief summary": "summary",
}

# Stopwords (compact English set) for stopword-ratio & density features.
STOPWORDS: set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "at",
    "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "once",
    "here", "there", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "can", "will", "just", "should", "now", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do",
    "does", "did", "doing", "would", "could", "of", "this", "that", "these",
    "those", "i", "you", "he", "she", "it", "we", "they", "them", "his", "her",
    "its", "our", "their", "my", "me", "am", "as", "what", "which", "who",
}
