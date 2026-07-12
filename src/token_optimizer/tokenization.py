"""
Tokenization utilities built on tiktoken with a deterministic regex fallback so
the pipeline never hard-fails when the tiktoken BPE file cannot be downloaded.

Also exposes token-density and per-role token accounting helpers.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, Iterable, List

from .config import MODEL_REGISTRY, DEFAULT_MODEL, FALLBACK_ENCODING

try:  # pragma: no cover - import guard
    import tiktoken

    _HAS_TIKTOKEN = True
except Exception:  # pragma: no cover
    _HAS_TIKTOKEN = False


# GPT-2/GPT-4 style fallback splitter (approximation of BPE granularity).
_FALLBACK_RE = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+""",
    re.IGNORECASE,
)


def _encoding_name_for_model(model: str) -> str:
    return MODEL_REGISTRY.get(model, (FALLBACK_ENCODING, 0))[0]


@lru_cache(maxsize=8)
def _get_encoder(encoding_name: str):
    """Return a tiktoken encoder or None if unavailable."""
    if not _HAS_TIKTOKEN:
        return None
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        try:
            return tiktoken.get_encoding(FALLBACK_ENCODING)
        except Exception:
            return None


class Tokenizer:
    """Thin wrapper that always returns a usable token count."""

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self.encoding_name = _encoding_name_for_model(model)
        self._enc = _get_encoder(self.encoding_name)
        self.backend = "tiktoken:" + self.encoding_name if self._enc else "regex-fallback"

    # -- core -------------------------------------------------------------- #
    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        if self._enc is not None:
            return self._enc.encode(text, disallowed_special=())
        # Fallback: map each regex piece to a pseudo-token id (length only matters).
        return list(range(len(self._fallback_pieces(text))))

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        return len(self._fallback_pieces(text))

    @staticmethod
    def _fallback_pieces(text: str) -> List[str]:
        pieces = [p for p in _FALLBACK_RE.findall(text) if p and not p.isspace()]
        # Heuristic inflation: long alpha words often split into >1 BPE token.
        expanded: List[str] = []
        for p in pieces:
            stripped = p.strip()
            if stripped.isalpha() and len(stripped) > 6:
                # ~1 token per 4 chars for long words
                n = max(1, round(len(stripped) / 4))
                expanded.extend([stripped] * n)
            else:
                expanded.append(p)
        return expanded

    # -- density & role accounting ---------------------------------------- #
    def density(self, text: str) -> float:
        """Characters per token. Low density => padded / low-information text."""
        n = self.count(text)
        if n == 0:
            return 0.0
        return len(text) / n

    def role_split(self, messages: Iterable) -> Dict[str, int]:
        """Token counts grouped by message role."""
        out: Dict[str, int] = {}
        for m in messages:
            out[m.role] = out.get(m.role, 0) + self.count(m.content)
        return out


@lru_cache(maxsize=8)
def get_tokenizer(model: str = DEFAULT_MODEL) -> Tokenizer:
    return Tokenizer(model)


def count_tokens(text: str, model: str = DEFAULT_MODEL) -> int:
    """Convenience one-shot token counter."""
    return get_tokenizer(model).count(text)


def context_window(model: str = DEFAULT_MODEL) -> int:
    return MODEL_REGISTRY.get(model, (FALLBACK_ENCODING, 8192))[1]
