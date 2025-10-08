"""Analysis routines for reflective and creative journaling.

This module coordinates:
- Emotion detection via a transformer classifier
- Light cause cue detection via spaCy
- Prompt construction and LLM generation (optional multi-pass)
- Retrieval of relevant past entries for context

Quality mode parameters (tokens, emotions count, retrieval_k, multi-pass)
are provided via config and can be toggled per-request.
"""
from typing import List, Optional

from config import (
    EMOTION_MIN_SCORE,
    STANDARD_EMOTION_MAX_COUNT,
    QUALITY_EMOTION_MAX_COUNT,
    STANDARD_MAX_TOKENS_DRAFT,
    QUALITY_MAX_TOKENS_DRAFT,
    STANDARD_MAX_TOKENS_FINAL,
    QUALITY_MAX_TOKENS_FINAL,
    STANDARD_RETRIEVAL_TOP_K,
    QUALITY_RETRIEVAL_TOP_K,
    STANDARD_USE_MULTIPASS,
    QUALITY_USE_MULTIPASS,
)
from models import get_emotion_classifier, get_nlp, get_llm
from prompts import reflection_prompt, creative_prompt, critique_prompt, polish_prompt
from retrieval import top_k_similar


def get_emotions(text: str, min_score: float = EMOTION_MIN_SCORE, max_emotions: int = STANDARD_EMOTION_MAX_COUNT):
    """Return top emotion candidates above a confidence threshold.

    The HF pipeline returns per-label scores; we sort by score and keep
    at most `max_emotions`. A small threshold avoids extremely weak signals
    that can add noise to reflective responses.
    """
    classifier = get_emotion_classifier()
    outputs = classifier(text)
    if isinstance(outputs, list) and outputs and isinstance(outputs[0], list):
        candidates = outputs[0]
    else:
        candidates = outputs
    emotions_sorted = sorted(candidates, key=lambda x: x.get("score", 0.0), reverse=True)
    filtered = [emo for emo in emotions_sorted if emo.get("score", 0.0) >= min_score]
    return filtered[:max_emotions]


def detect_causes(text: str):
    """Heuristically extract possible cause sentences from the entry.

    We treat occurrences of cue words ("because", "since", "as") or
    self-referential feeling statements (contains "feel") as potential
    causes to contextualize the reflection gently. This is intentionally
    simplistic and aims for recall over precision.
    """
    nlp = get_nlp()
    causes: List[str] = []
    doc = nlp(text)
    for sentence in getattr(doc, "sents", []):
        if any(token.text.lower() in ["because", "since", "as"] for token in sentence):
            causes.append(sentence.text.strip())
        elif "feel" in sentence.text.lower():
            causes.append(sentence.text.strip())
    return causes


def _generate(llm, prompt: str, max_tokens: int) -> str:
    """Guarded generation helper; returns empty string if LLM unavailable."""
    if llm is None:
        return ""
    return llm.generate(prompt, max_tokens=max_tokens)


def _refine_with_critique(llm, draft: str, max_tokens_final: int) -> str:
    """Optional multi-pass refinement: draft → short critique → polished output.

    This tends to improve clarity and specificity at the cost of latency.
    """
    if not draft:
        return draft
    critique = _generate(llm, critique_prompt(draft), max_tokens=200)
    if not critique:
        return draft
    polished = _generate(llm, polish_prompt(draft, critique), max_tokens=max_tokens_final)
    return polished or draft


def reflective(text: str, use_context: bool, quality_mode: bool = True, past_texts_override: Optional[List[str]] = None) -> str:
    """Generate a reflective response that speaks directly to the writer.

    - When `use_context` is True, include semantically similar past entries
      (or explicit `past_texts_override` if provided).
    - `quality_mode` toggles longer outputs, more emotions, and multi-pass.
    """
    llm = get_llm()

    # knobs we tweak for "standard" vs "quality" (tokens, context, passes)
    max_emotions = QUALITY_EMOTION_MAX_COUNT if quality_mode else STANDARD_EMOTION_MAX_COUNT
    retrieval_k = QUALITY_RETRIEVAL_TOP_K if quality_mode else STANDARD_RETRIEVAL_TOP_K
    max_tokens_draft = QUALITY_MAX_TOKENS_DRAFT if quality_mode else STANDARD_MAX_TOKENS_DRAFT
    max_tokens_final = QUALITY_MAX_TOKENS_FINAL if quality_mode else STANDARD_MAX_TOKENS_FINAL
    use_multipass = QUALITY_USE_MULTIPASS if quality_mode else STANDARD_USE_MULTIPASS

    emotions = get_emotions(text, max_emotions=max_emotions)
    causes = detect_causes(text)
    cause = causes[0] if causes else ""

    past_texts: Optional[List[str]] = None
    if past_texts_override and len(past_texts_override) > 0:
        past_texts = past_texts_override
    elif use_context:
        past_texts = [t for _, t in top_k_similar("reflective", text, k=retrieval_k)]

    reflections: List[str] = []
    for emo in emotions or [{"label": "emotion", "score": 1.0}]:
        prompt = reflection_prompt(text, emo.get("label", "emotion").lower(), cause, past_texts)
        draft = _generate(llm, prompt, max_tokens=max_tokens_draft)
        final = _refine_with_critique(llm, draft, max_tokens_final) if use_multipass else draft
        reflections.append((final or draft or "").strip())

    return "\n\n---\n\n".join([r for r in reflections if r]) or (
        "Sorry, I couldn't detect any strong emotions, but I'm here to help you reflect."
    )


def creative(text: str, use_context: bool, quality_mode: bool = True, past_texts_override: Optional[List[str]] = None) -> str:
    """Generate creative insight that surfaces themes and subtle emotional patterns.

    `use_context` and `quality_mode` behave as in `reflective`.
    """
    llm = get_llm()

    retrieval_k = QUALITY_RETRIEVAL_TOP_K if quality_mode else STANDARD_RETRIEVAL_TOP_K
    max_tokens_draft = QUALITY_MAX_TOKENS_DRAFT if quality_mode else STANDARD_MAX_TOKENS_DRAFT
    max_tokens_final = QUALITY_MAX_TOKENS_FINAL if quality_mode else STANDARD_MAX_TOKENS_FINAL
    use_multipass = QUALITY_USE_MULTIPASS if quality_mode else STANDARD_USE_MULTIPASS

    past_texts: Optional[List[str]] = None
    if past_texts_override and len(past_texts_override) > 0:
        past_texts = past_texts_override
    elif use_context:
        past_texts = [t for _, t in top_k_similar("creative", text, k=retrieval_k)]

    prompt = creative_prompt(text, past_texts)
    draft = _generate(llm, prompt, max_tokens=max_tokens_draft)
    final = _refine_with_critique(llm, draft, max_tokens_final) if use_multipass else draft
    return (final or draft or "").strip()
