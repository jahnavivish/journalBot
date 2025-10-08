"""Model loaders with process-lifetime caching.

We centralize loading of heavy components so:
- They initialize once per process
- Callers avoid import-time cost
- Device selection is explicit (CPU by default)
"""
import os
from functools import lru_cache
from typing import Optional

import spacy
from transformers import pipeline
from gpt4all import GPT4All

from config import EMOTION_MODEL, GPT4ALL_MODEL, EMBEDDING_MODEL

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@lru_cache(maxsize=1)
def get_emotion_classifier():
    """Return a Hugging Face text-classification pipeline for emotions."""
    return pipeline(
        "text-classification",
        model=EMOTION_MODEL,
        return_all_scores=True,
        device=-1,
    )


@lru_cache(maxsize=1)
def get_nlp():
    """Load spaCy English model (fallback to blank model if unavailable)."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        return spacy.blank("en")


@lru_cache(maxsize=1)
def get_llm() -> Optional[GPT4All]:
    """Return a GPT4All LLM instance, or None if the model cannot be loaded."""
    try:
        model_path = os.getenv("GPT4ALL_MODEL", GPT4ALL_MODEL)
        return GPT4All(model_path)
    except Exception:
        return None


@lru_cache(maxsize=1)
def get_embedder():
    """Return a sentence-transformers embedding model (lazy import)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)
