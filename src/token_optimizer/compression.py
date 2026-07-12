"""
Context-compression primitives (assignment Section B).

Each primitive is deterministic and offline:

  * rewrite_text        - prompt-rewriting heuristics (filler removal, verbose->concise,
                          whitespace collapse, politeness stripping).
  * dedup_segments      - drop semantically duplicate segments (flags precomputed).
  * filter_segments     - embedding-based relevance filtering vs the task/query.
  * summarize_segments  - extractive TextRank summarization to a token budget.
  * chunk_text          - re-exported sentence-aware chunking (structural strategy).

The primitives operate on *indices into the shared Analysis* so the optimizer can
chain them without recomputing embeddings.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Set

import numpy as np

from .config import FILLER_PHRASES, THRESHOLDS, VERBOSE_REPLACEMENTS
from .features import Analysis
from .schemas import InputType
from .segmentation import chunk_by_tokens  # re-export

_INSTRUCTION_RE = re.compile(
    r"\b(summariz|explain|write|generate|classif|extract|translat|list|answer|"
    r"analy|describe|compare|rewrite|return|output|format|step|must|should|do not|don't)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# Rewrite (pure text-level)
# --------------------------------------------------------------------------- #
_WS_RE = re.compile(r"[ \t]+")
_MULTINL_RE = re.compile(r"\n{3,}")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")


def _compile_phrase(phrase: str) -> re.Pattern:
    # match phrase as words, case-insensitive, with flexible whitespace
    pat = r"\b" + r"\s+".join(re.escape(w) for w in phrase.split()) + r"\b"
    return re.compile(pat, re.IGNORECASE)


_FILLER_PATTERNS = [(_compile_phrase(p), p) for p in FILLER_PHRASES]
_VERBOSE_PATTERNS = [(_compile_phrase(k), v) for k, v in VERBOSE_REPLACEMENTS.items()]


def rewrite_text(text: str) -> str:
    """Apply lossless-ish token-efficiency rewrites to a piece of text."""
    if not text:
        return text
    out = text

    # 1) verbose multi-word -> concise (do before filler so we don't strip needed words)
    for pat, repl in _VERBOSE_PATTERNS:
        out = pat.sub(repl, out)

    # 2) remove filler / politeness phrases
    for pat, _ in _FILLER_PATTERNS:
        out = pat.sub(" ", out)

    # 3) collapse whitespace and fix punctuation spacing
    out = _WS_RE.sub(" ", out)
    out = _SPACE_BEFORE_PUNCT.sub(r"\1", out)
    out = _MULTINL_RE.sub("\n\n", out)
    # collapse duplicate punctuation/spaces produced by removals
    out = re.sub(r"\s+\n", "\n", out)
    out = re.sub(r"\n[ \t]+", "\n", out)
    # orphaned punctuation left behind after removing filler appositives, e.g.
    # "team, needless to say, spent" -> "team,  , spent" -> "team, spent";
    # "Basically, at this point in time," -> ", now," -> "now,"
    out = re.sub(r",(\s*,)+", ",", out)            # ", ," -> ","
    out = re.sub(r"(^|[.!?]\s+)[,;:]\s*", r"\1", out)  # drop clause-leading comma
    out = re.sub(r"\s+([,.;:])", r"\1", out)       # no space before punctuation
    out = re.sub(r"([,;:])(?=[^\s])", r"\1 ", out)  # ensure one space after
    out = re.sub(r"([,.;:])\1+", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"^\s*[,;:]\s*", "", out)          # no leading punctuation

    # 4) recapitalize sentence starts that lost their leading word
    out = out.strip()
    if out:
        out = out[0].upper() + out[1:]
    return out


# --------------------------------------------------------------------------- #
# Protection: never drop instructions / system content
# --------------------------------------------------------------------------- #
def _is_protected(analysis: Analysis, idx: int) -> bool:
    s = analysis.segments[idx]
    if s.role == "system":
        return True
    if idx == 0:  # often the task line / title
        return True
    if _INSTRUCTION_RE.search(s.text):
        return True
    return False


# --------------------------------------------------------------------------- #
# Dedup
# --------------------------------------------------------------------------- #
_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def _norm_key(t: str) -> str:
    return _NORMALIZE_RE.sub(" ", (t or "").lower()).strip()


def dedup_segments(
    analysis: Analysis,
    indices: Sequence[int],
    text_overrides: Dict[int, str] = None,
) -> List[int]:
    """
    Drop (near-)duplicate segments, keeping the first occurrence.

    Combines two signals:
      * precomputed near-duplicate flags (embedding cosine, from analysis)
      * exact-normalized match on the *effective* text (post-rewrite), which
        catches duplicates that only become identical after rewriting.
    """
    text_overrides = text_overrides or {}
    kept: List[int] = []
    seen: dict = {}
    for i in indices:
        s = analysis.segments[i]
        protected = _is_protected(analysis, i)
        eff = text_overrides.get(i, s.text)
        key = _norm_key(eff)
        is_dup = s.is_duplicate or (key and key in seen)
        if is_dup and not protected:
            continue
        if key:
            seen[key] = i
        kept.append(i)
    return kept


# --------------------------------------------------------------------------- #
# Relevance filtering
# --------------------------------------------------------------------------- #
def filter_segments(
    analysis: Analysis,
    indices: Sequence[int],
    min_cosine: float = None,
    keep_top_p: float = None,
) -> List[int]:
    """
    Keep segments relevant to the task/query. A segment survives if it is
    protected, its relevance >= `min_cosine`, or it is needed to reach
    `keep_top_p` cumulative relevance mass. Never returns an empty list.
    """
    if not indices:
        return list(indices)
    min_cosine = THRESHOLDS.relevance_min_cosine if min_cosine is None else min_cosine
    keep_top_p = THRESHOLDS.relevance_keep_top_p if keep_top_p is None else keep_top_p

    rels = np.array([max(analysis.segments[i].relevance, 0.0) for i in indices])
    total = rels.sum() or 1.0
    order = np.argsort(-rels)  # high relevance first
    cum = 0.0
    keep_mask = {i: False for i in indices}
    for pos in order:
        idx = indices[pos]
        cum += rels[pos]
        keep_mask[idx] = True
        if cum / total >= keep_top_p:
            break

    kept = []
    for i in indices:
        s = analysis.segments[i]
        if _is_protected(analysis, i) or s.relevance >= min_cosine or keep_mask[i]:
            kept.append(i)
    return kept or list(indices)


# --------------------------------------------------------------------------- #
# Extractive summarization (TextRank)
# --------------------------------------------------------------------------- #
def _pagerank(sim: np.ndarray, damping: float = 0.85, iters: int = 60) -> np.ndarray:
    n = sim.shape[0]
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.ones(1)
    graph = sim.copy()
    np.fill_diagonal(graph, 0.0)
    graph[graph < 0] = 0.0
    row_sums = graph.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    transition = graph / row_sums
    scores = np.full(n, 1.0 / n)
    teleport = np.full(n, 1.0 / n)
    for _ in range(iters):
        new = (1 - damping) * teleport + damping * (transition.T @ scores)
        if np.linalg.norm(new - scores, 1) < 1e-8:
            scores = new
            break
        scores = new
    return scores


def summarize_segments(
    analysis: Analysis,
    indices: Sequence[int],
    tokenizer,
    target_ratio: float = None,
) -> List[int]:
    """
    Select the most central segments (TextRank) up to a token budget defined by
    `target_ratio` of the current token count, preserving original order.
    Protected segments are always retained.
    """
    if not indices:
        return list(indices)
    target_ratio = THRESHOLDS.summarize_target_ratio if target_ratio is None else target_ratio
    if len(indices) < THRESHOLDS.summarize_min_sentences:
        return list(indices)

    idx_arr = list(indices)
    sub = analysis.seg_embeddings[idx_arr]
    sim = np.clip(sub @ sub.T, -1.0, 1.0)
    scores = _pagerank(sim)

    # boost by relevance to the query so summaries stay on-task
    rel = np.array([max(analysis.segments[i].relevance, 0.0) for i in idx_arr])
    combined = 0.7 * scores + 0.3 * (rel / (rel.max() or 1.0))

    total_tokens = sum(analysis.segments[i].tokens for i in idx_arr)
    budget = max(1, int(total_tokens * target_ratio))

    protected = {i for i in idx_arr if _is_protected(analysis, i)}
    # always include protected first
    selected: Set[int] = set(protected)
    used = sum(analysis.segments[i].tokens for i in protected)

    ranked = sorted(range(len(idx_arr)), key=lambda p: -combined[p])
    for p in ranked:
        i = idx_arr[p]
        if i in selected:
            continue
        t = analysis.segments[i].tokens
        if used + t <= budget or not selected:
            selected.add(i)
            used += t
        if used >= budget:
            break

    kept = [i for i in idx_arr if i in selected]
    return kept or list(indices)


# --------------------------------------------------------------------------- #
# Reconstruction
# --------------------------------------------------------------------------- #
def reconstruct(
    analysis: Analysis,
    indices: Sequence[int],
    text_overrides: Dict[int, str] = None,
) -> str:
    """
    Rebuild text from kept segment indices. For conversations, group consecutive
    segments by role and re-emit "role: ..." blocks. For prompt/document, join
    with spaces/newlines to read naturally.
    """
    text_overrides = text_overrides or {}
    kept = sorted(indices)
    if not kept:
        return ""

    segs = analysis.segments
    is_conv = analysis.norm.input_type == InputType.conversation

    if not is_conv:
        parts = [text_overrides.get(i, segs[i].text).strip() for i in kept]
        parts = [p for p in parts if p]
        return " ".join(parts)

    # conversation: reassemble by role runs preserving order
    blocks: List[str] = []
    cur_role = None
    cur_texts: List[str] = []
    for i in kept:
        s = segs[i]
        txt = text_overrides.get(i, s.text).strip()
        if not txt:
            continue
        if s.role != cur_role:
            if cur_texts:
                blocks.append(f"{cur_role}: " + " ".join(cur_texts))
            cur_role = s.role
            cur_texts = [txt]
        else:
            cur_texts.append(txt)
    if cur_texts:
        blocks.append(f"{cur_role}: " + " ".join(cur_texts))
    return "\n".join(blocks)


chunk_text = chunk_by_tokens
