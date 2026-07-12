"""
Lightweight, offline meaning-preservation metric.

`content_similarity` is a cosine over content-word (non-stopword) frequency
vectors with light suffix stemming. Unlike a 2-document TF-IDF cosine it is
stable and interpretable: near-lossless rewrites score ~0.9+, while dropping
substantive sentences lowers the score proportionally to lost content.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List

from .config import STOPWORDS

_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def _stem(w: str) -> str:
    for suf in ("ing", "edly", "edly", "ies", "ied", "ed", "ly", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def _content_tokens(text: str) -> List[str]:
    toks = _WORD_RE.findall((text or "").lower())
    return [_stem(t) for t in toks if t not in STOPWORDS and len(t) > 2]


def content_similarity(a: str, b: str) -> float:
    """Symmetric cosine of content-word frequency vectors, in [0, 1]."""
    ta, tb = _content_tokens(a), _content_tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    ca, cb = Counter(ta), Counter(tb)
    vocab = set(ca) | set(cb)
    dot = sum(ca[w] * cb[w] for w in vocab)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return round(dot / (na * nb), 4)


def content_recall(original: str, optimized: str) -> float:
    """Fraction of the original's unique content words retained (coverage)."""
    orig = set(_content_tokens(original))
    opt = set(_content_tokens(optimized))
    if not orig:
        return 1.0
    return round(len(orig & opt) / len(orig), 4)
