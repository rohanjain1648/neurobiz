"""
Embedding provider with a graceful backend hierarchy:

1. SentenceTransformers (all-MiniLM-L6-v2)  -> best quality, requires `torch`.
2. TF-IDF (scikit-learn)                     -> default, fully offline, fast.

For within-document work (relevance, redundancy, clustering, topic segmentation)
a TF-IDF space fit on the document's own sentences is a strong, deterministic
signal — and it needs no model download and no GPU. The provider exposes a common
interface so downstream code is backend-agnostic.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

_ST_MODEL = None
_ST_TRIED = False


def _try_load_sentence_transformer():
    global _ST_MODEL, _ST_TRIED
    if _ST_TRIED:
        return _ST_MODEL
    _ST_TRIED = True
    try:
        import torch  # noqa: F401  (ST requires torch)
        from sentence_transformers import SentenceTransformer

        _ST_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _ST_MODEL = None
    return _ST_MODEL


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class EmbeddingProvider:
    """
    Encodes a *corpus* of texts into L2-normalized dense vectors.

    Because TF-IDF is corpus-relative, the provider is instantiated per call with
    the set of texts to embed (e.g. all sentences of one document). This keeps the
    relevance/redundancy geometry meaningful and self-contained.
    """

    def __init__(self, prefer_transformer: bool = True):
        self.backend = "tfidf"
        self._model = None
        if prefer_transformer:
            self._model = _try_load_sentence_transformer()
            if self._model is not None:
                self.backend = "sentence-transformers:all-MiniLM-L6-v2"

    def encode(self, texts: List[str]) -> np.ndarray:
        """Return an (n, d) matrix of L2-normalized embeddings."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        if self._model is not None:
            vecs = self._model.encode(
                texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
            )
            return vecs.astype(np.float32)

        return self._tfidf_encode(texts)

    def _tfidf_encode(self, texts: List[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Guard: TF-IDF needs >= 1 non-empty doc; degenerate corpora -> zeros.
        cleaned = [t if t and t.strip() else " " for t in texts]
        try:
            vec = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
                stop_words="english",
            )
            mat = vec.fit_transform(cleaned)
            dense = np.asarray(mat.todense(), dtype=np.float32)
        except ValueError:
            # empty vocabulary (e.g. all stopwords) -> fall back to char n-grams
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            mat = vec.fit_transform(cleaned)
            dense = np.asarray(mat.todense(), dtype=np.float32)
        if dense.shape[1] == 0:
            dense = np.ones((len(cleaned), 1), dtype=np.float32)
        return _normalize_rows(dense)


def cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity for L2-normalized rows (i.e. dot product)."""
    if vectors.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    return np.clip(vectors @ vectors.T, -1.0, 1.0)


def cosine_to(vectors: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    """Cosine of each row in `vectors` against a single `query_vec` (1, d)."""
    if vectors.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    q = query_vec.reshape(1, -1)
    q = q / (np.linalg.norm(q) or 1.0)
    return np.clip((vectors @ q.T).ravel(), -1.0, 1.0)


def embed_pair_similarity(a: str, b: str, prefer_transformer: bool = False) -> float:
    """Standalone cosine similarity between two texts (used for meaning checks)."""
    if not a.strip() or not b.strip():
        return 0.0
    provider = EmbeddingProvider(prefer_transformer=prefer_transformer)
    vecs = provider.encode([a, b])
    if vecs.shape[0] < 2:
        return 0.0
    return float(np.clip(vecs[0] @ vecs[1], -1.0, 1.0))
