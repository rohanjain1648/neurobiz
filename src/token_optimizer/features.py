"""
Feature extraction (assignment Task 2).

Produces a flat, serializable feature dictionary spanning three families:

  Token-level   : raw_token_count, token_density, repetition_score, stopword_ratio
  Semantic      : embedding similarity clusters, redundant-segment detection,
                  topic segmentation, context-relevance scoring
  Structural    : prompt structure, role token split, long-tail context,
                  chunk boundary quality

It also returns a rich `Analysis` object (segments with embeddings, cosine matrix,
duplicates, clusters, topics, relevance) that the compression and inefficiency
modules reuse — so heavy work (embeddings) happens exactly once per request.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import FILLER_PHRASES, STOPWORDS, THRESHOLDS, VERBOSE_REPLACEMENTS
from .embeddings import EmbeddingProvider, cosine_matrix, cosine_to
from .schemas import NormalizedInput, Segment
from .segmentation import chunk_by_tokens, split_sentences, topic_segments, words
from .tokenization import Tokenizer, context_window


# --------------------------------------------------------------------------- #
# Analysis container
# --------------------------------------------------------------------------- #
@dataclass
class Analysis:
    norm: NormalizedInput
    segments: List[Segment]
    seg_embeddings: np.ndarray          # (n, d)
    query_vec: np.ndarray               # (d,)
    cos: np.ndarray                     # (n, n) segment-segment cosine
    features: Dict[str, object] = field(default_factory=dict)
    embedding_backend: str = ""
    tokenizer_backend: str = ""

    @property
    def n(self) -> int:
        return len(self.segments)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def _normalize_text(t: str) -> str:
    return _NORMALIZE_RE.sub(" ", t.lower()).strip()


def _phrase_re(phrase: str) -> str:
    return r"\b" + r"\s+".join(re.escape(w) for w in phrase.split()) + r"\b"


_FILLER_COMBINED = re.compile("|".join(_phrase_re(p) for p in FILLER_PHRASES), re.IGNORECASE)
_VERBOSE_COMBINED = re.compile("|".join(_phrase_re(k) for k in VERBOSE_REPLACEMENTS), re.IGNORECASE)


def _ngram_repetition(tokens: List[str], n: int = 3) -> float:
    """1 - unique/total n-grams. 0 => no repetition; higher => more repeated spans."""
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - (len(set(grams)) / len(grams))


def _union_find_clusters(cos: np.ndarray, threshold: float = 0.5) -> List[int]:
    """Greedy connected-components clustering on a cosine-similarity graph."""
    n = cos.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if cos[i, j] >= threshold:
                union(i, j)
    roots = {}
    labels = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels.append(roots[r])
    return labels


# --------------------------------------------------------------------------- #
# Segmentation into role-tagged sentences
# --------------------------------------------------------------------------- #
def _build_segments(norm: NormalizedInput, tokenizer: Tokenizer) -> List[Segment]:
    segments: List[Segment] = []
    idx = 0
    for msg in norm.messages:
        for sent in split_sentences(msg.content):
            segments.append(
                Segment(
                    text=sent,
                    index=idx,
                    role=msg.role,
                    tokens=tokenizer.count(sent),
                )
            )
            idx += 1
    return segments


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def analyze(
    norm: NormalizedInput,
    tokenizer: Tokenizer,
    embedder: Optional[EmbeddingProvider] = None,
    model: str = "gpt-4o",
) -> Analysis:
    embedder = embedder or EmbeddingProvider()
    segments = _build_segments(norm, tokenizer)
    n = len(segments)

    # ---- embeddings (segments + query share one vector space) ---- #
    seg_texts = [s.text for s in segments]
    corpus = seg_texts + [norm.query or (seg_texts[0] if seg_texts else "")]
    all_vecs = embedder.encode(corpus) if corpus else np.zeros((0, 1), np.float32)
    if all_vecs.shape[0] >= 1:
        query_vec = all_vecs[-1]
        seg_vecs = all_vecs[:-1] if n > 0 else np.zeros((0, all_vecs.shape[1]), np.float32)
    else:
        query_vec = np.zeros((1,), np.float32)
        seg_vecs = np.zeros((0, 1), np.float32)

    cos = cosine_matrix(seg_vecs)
    relevance = cosine_to(seg_vecs, query_vec) if n else np.zeros((0,), np.float32)

    # ---- duplicates: exact-normalized then near-duplicate cosine ---- #
    seen: Dict[str, int] = {}
    for i, s in enumerate(segments):
        key = _normalize_text(s.text)
        if not key:
            continue
        if key in seen:
            s.is_duplicate = True
            s.duplicate_of = seen[key]
        else:
            seen[key] = i
    if n > 1:
        for i in range(n):
            if segments[i].is_duplicate:
                continue
            for j in range(i + 1, n):
                if segments[j].is_duplicate:
                    continue
                if cos[i, j] >= THRESHOLDS.near_duplicate_cosine:
                    segments[j].is_duplicate = True
                    segments[j].duplicate_of = i

    # ---- clusters & topics ---- #
    clusters = _union_find_clusters(cos, threshold=0.5) if n else []
    topics = topic_segments(seg_vecs) if n else []
    for i, s in enumerate(segments):
        s.relevance = float(relevance[i]) if n else 0.0
        s.cluster = clusters[i] if clusters else -1
        s.topic = topics[i] if topics else 0

    analysis = Analysis(
        norm=norm,
        segments=segments,
        seg_embeddings=seg_vecs,
        query_vec=query_vec,
        cos=cos,
        embedding_backend=embedder.backend,
        tokenizer_backend=tokenizer.backend,
    )
    analysis.features = _compute_features(analysis, tokenizer, model)
    return analysis


# --------------------------------------------------------------------------- #
# Feature computation
# --------------------------------------------------------------------------- #
def _compute_features(analysis: Analysis, tokenizer: Tokenizer, model: str) -> Dict[str, object]:
    norm = analysis.norm
    segs = analysis.segments
    full_text = norm.raw_text
    all_words = words(full_text)
    total_tokens = tokenizer.count(full_text)

    # ---------------- Token-level ---------------- #
    stopword_count = sum(1 for w in all_words if w in STOPWORDS)
    stopword_ratio = stopword_count / len(all_words) if all_words else 0.0
    repetition = max(_ngram_repetition(all_words, 3), _ngram_repetition(all_words, 2) * 0.6)
    density = tokenizer.density(full_text)
    filler_count = len(_FILLER_COMBINED.findall(full_text))
    verbose_count = len(_VERBOSE_COMBINED.findall(full_text))
    verbosity_score = (filler_count + verbose_count) / max(len(all_words) / 20.0, 1.0)

    # ---------------- Semantic ---------------- #
    n = len(segs)
    dup_segments = [s for s in segs if s.is_duplicate]
    dup_tokens = sum(s.tokens for s in dup_segments)
    redundancy_ratio = dup_tokens / total_tokens if total_tokens else 0.0
    num_clusters = len({s.cluster for s in segs}) if n else 0
    # cluster with most members (semantic concentration)
    cluster_sizes: Dict[int, int] = {}
    for s in segs:
        cluster_sizes[s.cluster] = cluster_sizes.get(s.cluster, 0) + 1
    largest_cluster_frac = (max(cluster_sizes.values()) / n) if n else 0.0
    num_topics = len({s.topic for s in segs}) if n else 0
    relevances = [s.relevance for s in segs]
    mean_relevance = float(np.mean(relevances)) if relevances else 0.0
    low_rel = [s for s in segs if s.relevance < THRESHOLDS.long_tail_relevance]
    low_rel_tokens = sum(s.tokens for s in low_rel)

    # mean pairwise similarity (excludes diagonal) -> global redundancy signal
    if n > 1:
        iu = np.triu_indices(n, k=1)
        mean_pair_sim = float(np.mean(analysis.cos[iu])) if iu[0].size else 0.0
    else:
        mean_pair_sim = 0.0

    # ---------------- Structural ---------------- #
    role_split = tokenizer.role_split(norm.messages)
    role_frac = {r: (t / total_tokens if total_tokens else 0.0) for r, t in role_split.items()}
    avg_seg_tokens = float(np.mean([s.tokens for s in segs])) if segs else 0.0
    chunks = chunk_by_tokens(full_text, tokenizer)
    chunk_boundary_quality = (
        float(np.mean([c["boundary_quality"] for c in chunks])) if chunks else 1.0
    )
    ctx_window = context_window(model)
    context_utilization = total_tokens / ctx_window if ctx_window else 0.0

    # simple prompt-structure heuristics
    lowered = full_text.lower()
    has_system = any(m.role == "system" for m in norm.messages)
    has_examples = bool(re.search(r"\b(example|for instance|e\.g\.|input:|output:)\b", lowered))
    has_instruction = bool(
        re.search(r"\b(summarize|explain|write|generate|classify|extract|translate|list|answer|analyze|describe)\b", lowered)
    )

    features: Dict[str, object] = {
        # token-level
        "raw_token_count": int(total_tokens),
        "char_count": len(full_text),
        "word_count": len(all_words),
        "token_density": round(density, 3),
        "repetition_score": round(repetition, 4),
        "stopword_ratio": round(stopword_ratio, 4),
        "filler_phrase_count": filler_count,
        "verbose_phrase_count": verbose_count,
        "verbosity_score": round(verbosity_score, 4),
        # semantic
        "num_segments": n,
        "num_semantic_clusters": num_clusters,
        "largest_cluster_fraction": round(largest_cluster_frac, 4),
        "redundant_segments": len(dup_segments),
        "redundant_tokens": int(dup_tokens),
        "redundancy_ratio": round(redundancy_ratio, 4),
        "mean_pairwise_similarity": round(mean_pair_sim, 4),
        "num_topics": num_topics,
        "mean_context_relevance": round(mean_relevance, 4),
        "low_relevance_segments": len(low_rel),
        "low_relevance_tokens": int(low_rel_tokens),
        # structural
        "role_token_split": {k: int(v) for k, v in role_split.items()},
        "role_token_fraction": {k: round(v, 4) for k, v in role_frac.items()},
        "avg_segment_tokens": round(avg_seg_tokens, 2),
        "num_chunks_512": len(chunks),
        "chunk_boundary_quality": round(chunk_boundary_quality, 3),
        "context_window": ctx_window,
        "context_utilization": round(context_utilization, 4),
        "truncation_risk": bool(total_tokens > ctx_window),
        "has_system_prompt": has_system,
        "has_examples": has_examples,
        "has_instruction": has_instruction,
        "input_type": norm.input_type.value,
    }
    return features


def cost_label(raw_token_count: int) -> str:
    from .config import COST_TIERS

    for label, ceil in COST_TIERS:
        if raw_token_count <= ceil:
            return label
    return "High-Cost"
