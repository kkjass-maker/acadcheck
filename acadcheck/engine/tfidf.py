"""TF-IDF comparison: weighted word overlap at sentence and document level.

* Sentence level: every submission sentence is compared with every source
  sentence using TF-IDF vectors of 1-2 word terms. Consecutive matched
  sentences on the same source diagonal are grouped into one passage so the
  report shows a readable excerpt instead of a wall of single sentences.
* Document level: one cosine similarity per source, used only for ranking the
  sources in the report. It is reported separately from the passage evidence.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..config import Settings
from ..models import MATCH_TFIDF, Document
from .passages import group_sentence_matches
from .types import RawMatch

__all__ = ["document_similarities", "tfidf_matches"]


def _vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        stop_words="english",
        dtype=np.float32,
    )


def document_similarities(
    sources: Sequence[Document], submission: Document, cfg: Settings
) -> dict[str, float]:
    """Cosine similarity of the whole submission against each source."""
    if not sources or not submission.tokens:
        return {}
    try:
        vectorizer = _vectorizer()
        matrix = vectorizer.fit_transform([source.norm.text for source in sources])
        submission_vector = vectorizer.transform([submission.norm.text])
    except ValueError:  # empty vocabulary
        return {}
    scores = cosine_similarity(submission_vector, matrix)[0]
    return {
        source.id: round(float(score), 4)
        for source, score in zip(sources, scores)
    }


def tfidf_matches(
    sources: Sequence[Document], submission: Document, cfg: Settings
) -> list[RawMatch]:
    source_units = [
        (source, index, sentence)
        for source in sources
        for index, sentence in enumerate(source.sentences)
        if len(sentence.words) >= cfg.tfidf_min_sentence_words
    ][: max(1, cfg.tfidf_max_source_sentences)]
    submission_units = [
        sentence
        for sentence in submission.sentences
        if len(sentence.words) >= cfg.tfidf_min_sentence_words
    ]
    if not source_units or not submission_units:
        return []

    try:
        vectorizer = _vectorizer()
        source_matrix = vectorizer.fit_transform([unit[2].text for unit in source_units])
        submission_matrix = vectorizer.transform([sentence.text for sentence in submission_units])
    except ValueError:  # empty vocabulary
        return []

    similarity = cosine_similarity(submission_matrix, source_matrix)
    best_indices = similarity.argmax(axis=1)
    best_scores = similarity.max(axis=1)
    selected = [
        (position, int(best_indices[position]), float(best_scores[position]))
        for position in range(len(submission_units))
        if float(best_scores[position]) >= cfg.tfidf_passage_threshold
    ]
    if not selected:
        return []

    return group_sentence_matches(
        submission_units,
        source_units,
        selected,
        match_type=MATCH_TFIDF,
        note=lambda confidence, count: (
            f"Shared weighted vocabulary (TF-IDF, 1-2 word terms) with cosine "
            f"{confidence:.2f} across {count} sentence(s); wording may differ."
        ),
    )
