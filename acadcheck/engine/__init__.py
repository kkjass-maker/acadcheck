"""Detection pipeline orchestration.

The engine is source-agnostic: it compares a submission against any documents
it is given (retrieved web pages, local corpus documents, or both). Online
discovery happens before this module runs, so adding a search provider never
touches the matchers.

Stage order matters: exact phrase matching first (strongest evidence), then
TF-IDF word overlap, then optional semantic matching. The aggregator resolves
overlaps so no passage is counted twice.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Callable, Sequence

from ..config import Settings
from ..models import (
    MATCH_EXACT,
    MATCH_SEMANTIC,
    MATCH_TFIDF,
    AnalysisResult,
    Document,
    OnlineSearchReport,
)
from .aggregate import aggregate
from .exact import ExactMatcher
from .semantic import semantic_matches
from .tfidf import document_similarities, tfidf_matches

__all__ = ["AnalysisInputError", "ProgressCallback", "analyze"]

ProgressCallback = Callable[[float, str], None]


class AnalysisInputError(ValueError):
    """Raised when a check cannot run (for example an empty comparison set)."""


def _notify(progress: ProgressCallback | None, fraction: float, message: str) -> None:
    if progress is None:
        return
    try:
        progress(max(0.0, min(1.0, fraction)), message)
    except Exception:  # a UI problem must not abort a completed analysis
        pass


def analyze(
    submission: Document,
    sources: Sequence[Document],
    cfg: Settings,
    *,
    include_semantic: bool | None = None,
    warnings: Sequence[str] = (),
    progress: ProgressCallback | None = None,
    online: OnlineSearchReport | None = None,
) -> AnalysisResult:
    """Run every enabled detector over the provided comparison documents."""
    started = time.perf_counter()
    notes = list(warnings)
    if online is not None:
        notes.extend(online.warnings)

    if not sources and online is None:
        raise AnalysisInputError(
            "No documents to compare against. Enable online search, or add a "
            "source document to the local repository."
        )
    if submission.word_count < cfg.min_document_words:
        raise AnalysisInputError(
            f"The submission has {submission.word_count} words; at least "
            f"{cfg.min_document_words} are required for a meaningful comparison."
        )

    if include_semantic is None:
        include_semantic = cfg.semantic_enabled

    _notify(progress, 0.05, "Indexing the comparison sources ...")
    exact = ExactMatcher(sources, cfg)

    _notify(progress, 0.20, "Searching for exact phrase matches ...")
    matches = list(exact.match(submission))

    _notify(progress, 0.40, "Comparing weighted vocabulary (TF-IDF) ...")
    matches.extend(tfidf_matches(sources, submission, cfg))
    similarities = document_similarities(sources, submission, cfg)

    if include_semantic:
        _notify(progress, 0.60, "Computing sentence embeddings ...")
        semantic_found, semantic_status = semantic_matches(sources, submission, cfg)
        matches.extend(semantic_found)
    else:
        semantic_status = "disabled for this check"

    _notify(progress, 0.78, "Aggregating evidence without double-counting ...")
    aggregation = aggregate(
        matches,
        submission,
        {source.id: source for source in sources},
        similarities,
        cfg,
    )

    notes.extend(aggregation.warnings)
    _notify(progress, 0.97, "Preparing the report ...")

    analyzable = aggregation.analyzable_word_chars
    match_percentages = {
        match_type: (
            round(aggregation.matched_word_chars_by_type.get(match_type, 0) / analyzable * 100.0, 2)
            if analyzable
            else 0.0
        )
        for match_type in (MATCH_EXACT, MATCH_TFIDF, MATCH_SEMANTIC)
    }

    result = AnalysisResult(
        submission_title=submission.title,
        word_count=aggregation.total_words,
        analyzable_word_chars=aggregation.analyzable_word_chars,
        matched_word_chars=aggregation.matched_word_chars,
        matched_percentage=aggregation.matched_percentage,
        matched_words=aggregation.matched_words,
        sources=aggregation.sources,
        passages=aggregation.passages,
        discovered=list(online.discovered) if online else [],
        semantic_status=semantic_status,
        discovery_status=(
            online.status if online else "not requested for this check"
        ),
        corpus_size=len(sources),
        thresholds=cfg.matching_thresholds(),
        warnings=notes,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        elapsed_seconds=round(time.perf_counter() - started, 3),
        match_percentages=match_percentages,
        online_discovered=online.discovered_count if online else 0,
        online_fetched=online.fetched_count if online else 0,
        online_verified=sum(
            1 for summary in aggregation.sources if summary.passages and summary.url
        ),
        providers=list(online.providers) if online else [],
        search_queries=list(online.queries) if online else [],
        provider_stats=list(online.provider_stats) if online else [],
    )
    _notify(progress, 1.0, "Analysis complete.")
    return result
