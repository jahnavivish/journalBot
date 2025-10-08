"""Semantic retrieval over saved entries using transformer embeddings.

Notes:
- We normalize embeddings and use cosine similarity (via dot product).
- An in-process LRU cache avoids re-embedding repeated texts during a session.
- For multi-user or large corpora, prefer a vector DB and persisted embeddings.
"""
from typing import List, Tuple

import numpy as np
from functools import lru_cache

from models import get_embedder
from storage import load_all_entries


@lru_cache(maxsize=1024)
def _embed_cached(text: str) -> np.ndarray:
    """Return a single normalized embedding for the provided text (cached)."""
    embedder = get_embedder()
    vec = embedder.encode([text], normalize_embeddings=True)
    return np.array(vec[0], dtype=np.float32)


def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed a list of texts, leveraging the per-text LRU cache when possible."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)  # typical MiniLM dim
    vecs = [_embed_cached(t) for t in texts]
    return np.stack(vecs, axis=0)


def top_k_similar(mode: str, query_text: str, k: int | None = None) -> List[Tuple[float, str]]:
    """Return top-k past entry texts most similar to the query text for `mode`."""
    entries = load_all_entries(mode)
    if not entries:
        return []

    corpus_texts = [e.get("text", "") for e in entries if e.get("text")]
    if not corpus_texts:
        return []

    k = k or 5

    query_vec = embed_texts([query_text])  # shape (1, d)
    corpus_vecs = embed_texts(corpus_texts)  # shape (n, d)

    # cosine similarity since vectors are normalized: dot product
    sims = (corpus_vecs @ query_vec.T).squeeze(-1)  # shape (n,)
    idxs = np.argsort(-sims)[:k]

    results: List[Tuple[float, str]] = []
    for idx in idxs:
        results.append((float(sims[idx]), corpus_texts[idx]))
    return results
