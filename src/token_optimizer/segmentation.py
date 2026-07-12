"""
Text segmentation utilities:

* `split_sentences`  - robust sentence splitter (nltk punkt if available, regex
  fallback otherwise).
* `chunk_by_tokens`  - fixed-size token chunking with overlap + a boundary-quality
  score describing how "clean" each chunk break is.
* `topic_segments`   - TextTiling-lite topic segmentation over sentence embeddings.
"""
from __future__ import annotations

import re
from typing import List, Tuple

import numpy as np

from .config import THRESHOLDS

# ---- sentence splitting --------------------------------------------------- #
_NLTK_OK = False
try:  # pragma: no cover
    import nltk

    try:
        nltk.data.find("tokenizers/punkt")
        _NLTK_OK = True
    except LookupError:
        _NLTK_OK = False
except Exception:  # pragma: no cover
    _NLTK_OK = False

# Regex fallback: split on sentence-ending punctuation followed by whitespace +
# capital / digit / quote, while trying not to split common abbreviations.
_ABBREV = r"(?<!\b(?:[A-Z]|Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Inc|Ltd|Co))"
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])[\"'\)\]]?\s+(?=[A-Z0-9\"'\(])")
_NEWLINE_SPLIT_RE = re.compile(r"\n{2,}")


def split_sentences(text: str) -> List[str]:
    """Split text into sentences; always returns at least the trimmed input."""
    text = (text or "").strip()
    if not text:
        return []

    # First honor hard paragraph breaks, then sentence-split within.
    sentences: List[str] = []
    for block in _NEWLINE_SPLIT_RE.split(text):
        block = block.strip()
        if not block:
            continue
        if _NLTK_OK:
            try:
                sentences.extend(s.strip() for s in nltk.sent_tokenize(block) if s.strip())
                continue
            except Exception:
                pass
        parts = _SENT_SPLIT_RE.split(block)
        sentences.extend(p.strip() for p in parts if p.strip())

    return sentences or [text]


# ---- word tokenization (for repetition / stopword features) --------------- #
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def words(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


# ---- token-based chunking ------------------------------------------------- #
def chunk_by_tokens(
    text: str,
    tokenizer,
    max_tokens: int = None,
    overlap: int = None,
) -> List[dict]:
    """
    Chunk text into windows of ~`max_tokens` tokens, preferring sentence
    boundaries, with `overlap` tokens carried between adjacent chunks.

    Returns a list of dicts: {text, tokens, boundary_quality}.
    boundary_quality in [0,1]: 1.0 => chunk ends exactly on a sentence boundary;
    lower => the break fell mid-sentence (worse for retrieval coherence).
    """
    max_tokens = max_tokens or THRESHOLDS.chunk_max_tokens
    overlap = overlap if overlap is not None else THRESHOLDS.chunk_overlap_tokens
    sents = split_sentences(text)
    if not sents:
        return []

    sent_tokens = [tokenizer.count(s) for s in sents]
    chunks: List[dict] = []
    i = 0
    n = len(sents)
    while i < n:
        cur: List[str] = []
        cur_tok = 0
        j = i
        while j < n and (cur_tok + sent_tokens[j] <= max_tokens or not cur):
            cur.append(sents[j])
            cur_tok += sent_tokens[j]
            j += 1
        chunk_text = " ".join(cur)
        # boundary quality: clean if we stopped because the next sentence didn't fit
        # (i.e. we ended on a full sentence), which is always true here => 1.0,
        # unless a single sentence exceeded max_tokens (hard mid-sentence break).
        boundary_quality = 1.0 if len(cur) >= 1 and cur_tok <= max_tokens else 0.5
        chunks.append(
            {
                "text": chunk_text,
                "tokens": tokenizer.count(chunk_text),
                "boundary_quality": round(boundary_quality, 3),
            }
        )
        if j >= n:
            break
        # step back for overlap
        back = 0
        k = j - 1
        while k > i and back < overlap:
            back += sent_tokens[k]
            k -= 1
        i = max(k + 1, i + 1)
    return chunks


# ---- topic segmentation (TextTiling-lite) --------------------------------- #
def topic_segments(embeddings: np.ndarray, window: int = None, depth_threshold: float = None) -> List[int]:
    """
    Assign a topic id to each sentence based on similarity valleys between
    adjacent windows of sentences.

    `embeddings`: (n_sentences, d) L2-normalized.
    Returns a list of topic ids (same length as embeddings).
    """
    window = window or THRESHOLDS.topic_window
    depth_threshold = depth_threshold if depth_threshold is not None else THRESHOLDS.topic_depth_threshold
    n = embeddings.shape[0]
    if n <= 2:
        return [0] * n

    # gap score between position i and i+1: cosine of mean(window before) vs mean(window after)
    gaps = np.ones(n - 1, dtype=np.float32)
    for i in range(n - 1):
        left = embeddings[max(0, i - window + 1): i + 1]
        right = embeddings[i + 1: i + 1 + window]
        if left.shape[0] == 0 or right.shape[0] == 0:
            continue
        l = left.mean(axis=0)
        r = right.mean(axis=0)
        denom = (np.linalg.norm(l) * np.linalg.norm(r)) or 1.0
        gaps[i] = float(np.dot(l, r) / denom)

    # depth score: how deep the valley at i is relative to its local peaks
    topics = [0] * n
    tid = 0
    for i in range(n - 1):
        left_peak = gaps[max(0, i - window): i + 1].max() if i >= 0 else gaps[i]
        right_peak = gaps[i: min(n - 1, i + window + 1)].max()
        depth = (left_peak - gaps[i]) + (right_peak - gaps[i])
        if depth > depth_threshold:
            tid += 1
        topics[i + 1] = tid
    return topics
