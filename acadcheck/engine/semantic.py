"""Optional semantic similarity using sentence-transformer embeddings.

This module is an optional extra: when ``sentence-transformers`` is not
installed (or the model cannot be loaded), the check still runs and the report
states that semantic detection was unavailable. Nothing is faked.

Embedding cosine similarity is a heuristic for "similar meaning". It is
reported with its own match type and confidence so it is never confused with
verified verbatim copying.
"""

from __future__ import annotations

import importlib
from typing import Sequence

import numpy as np

from ..config import Settings
from ..models import MATCH_SEMANTIC, Document
from .passages import group_sentence_matches
from .types import RawMatch

__all__ = ["semantic_matches", "semantic_availability"]

_MODEL_CACHE: dict[str, object] = {}


def semantic_availability(model_name: str) -> tuple[bool, str]:
    """Cheap availability probe used by the Settings page (no model download)."""
    try:
        importlib.import_module("sentence_transformers")
    except Exception:
        return False, "sentence-transformers is not installed"
    return True, f"sentence-transformers is installed (model: {model_name})"


def _load_model(model_name: str):
    try:
        module = importlib.import_module("sentence_transformers")
    except Exception as exc:  # ImportError or broken install
        return None, (
            "unavailable: sentence-transformers is not installed "
            f"({exc.__class__.__name__})."
        )
    cached = _MODEL_CACHE.get(model_name)
    if cached is not None:
        return cached, "ok"
    try:
        model = module.SentenceTransformer(model_name, device="cpu")
    except Exception as exc:
        return None, (
            "unavailable: the embedding model could not be loaded "
            f"({exc.__class__.__name__}: {exc})."
        )
    _MODEL_CACHE[model_name] = model
    return model, "ok"


def semantic_matches(
    sources: Sequence[Document], submission: Document, cfg: Settings
) -> tuple[list[RawMatch], str]:
    if not cfg.semantic_enabled:
        return [], "disabled in settings"
    if not sources:
        return [], "ran; no source content was available to compare"

    model, status = _load_model(cfg.semantic_model)
    if model is None:
        return [], status

    source_units = [
        (source, index, sentence)
        for source in sources
        for index, sentence in enumerate(source.sentences)
        if len(sentence.words) >= cfg.semantic_min_sentence_words
    ][: max(1, cfg.semantic_max_source_sentences)]
    submission_units = [
        sentence
        for sentence in submission.sentences
        if len(sentence.words) >= cfg.semantic_min_sentence_words
    ][: max(1, cfg.semantic_max_submission_sentences)]

    if not source_units or not submission_units:
        return [], "ran; no sentences met the minimum length"

    try:
        source_embeddings = np.asarray(
            model.encode(
                [unit[2].text for unit in source_units],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        submission_embeddings = np.asarray(
            model.encode(
                [sentence.text for sentence in submission_units],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
    except Exception as exc:
        return [], f"unavailable: embedding failed ({exc.__class__.__name__})."

    similarity = submission_embeddings @ source_embeddings.T

    selected: list[tuple[int, int, float]] = []
    for position in range(len(submission_units)):
        best_index = int(similarity[position].argmax())
        best_score = float(similarity[position][best_index])
        if best_score >= cfg.semantic_threshold:
            selected.append((position, best_index, best_score))
    if not selected:
        return (
            [],
            f"ran with {cfg.semantic_model} over "
            f"{len(submission_units)}x{len(source_units)} sentence pairs; "
            "no pair reached the threshold",
        )

    matches = group_sentence_matches(
        submission_units,
        source_units,
        selected,
        match_type=MATCH_SEMANTIC,
        note=lambda confidence, count: (
            f"Sentence-embedding cosine similarity {confidence:.2f} across "
            f"{count} sentence(s); the meaning overlaps even though the "
            "wording differs."
        ),
    )
    return (
        matches,
        f"ran with {cfg.semantic_model} over "
        f"{len(submission_units)}x{len(source_units)} sentence pairs",
    )
