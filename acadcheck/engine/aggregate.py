"""Overlap-aware evidence aggregation.

Matchers produce raw matches whose spans may overlap: an exact quote usually
sits inside a longer TF-IDF or semantic passage. Aggregation resolves overlaps
at word granularity so that

* one passage is never counted twice;
* the strongest evidence keeps its exact span (exact > TF-IDF > semantic);
* the reported percentage is a union of covered words, not a sum of scores,
  while each detector's own share is reported separately.

Evidence quotes are taken from the original document through the normalized
text's offset map, so the report always shows what the user actually wrote.
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Mapping, Sequence

from ..config import Settings
from ..models import (
    MATCH_TYPE_ORDER,
    Document,
    MatchedPassage,
    SourceSummary,
)
from .types import AggregationResult, RawMatch

__all__ = ["aggregate", "clean_quote"]


def clean_quote(text: str) -> str:
    """Collapse whitespace so quotes render as a single readable passage."""
    return " ".join(text.split())


def aggregate(
    matches: Sequence[RawMatch],
    submission: Document,
    sources: Mapping[str, Document],
    document_similarities: Mapping[str, float],
    cfg: Settings,
) -> AggregationResult:
    tokens = submission.tokens
    total_word_chars = sum(max(0, token.end - token.start) for token in tokens)
    total_words = len(tokens)

    # Strongest evidence first: higher confidence, then match-type priority.
    ordered = sorted(
        matches,
        key=lambda item: (
            -item.confidence,
            -MATCH_TYPE_ORDER.get(item.match_type, 0),
            item.submission_start,
        ),
    )

    covered = bytearray(total_words)
    segments: list[tuple[int, int, RawMatch]] = []

    for match in ordered:
        word_start = bisect_left(submission.token_starts, match.submission_start)
        word_end = bisect_left(submission.token_starts, match.submission_end)
        if word_end <= word_start:
            continue
        index = word_start
        while index < word_end:
            if covered[index]:
                index += 1
                continue
            run_end = index + 1
            while run_end < word_end and not covered[run_end]:
                run_end += 1
            segments.append((index, run_end, match))
            for position in range(index, run_end):
                covered[position] = 1
            index = run_end

    # Merge adjacent claims from the same source and same detector.
    merged: list[dict[str, object]] = []
    for word_start, word_end, match in segments:
        if merged:
            previous = merged[-1]
            previous_match: RawMatch = previous["match"]  # type: ignore[assignment]
            adjacent_words = word_start <= int(previous["word_end"]) + 1
            same_source = previous_match.source_id == match.source_id
            same_type = previous_match.match_type == match.match_type
            close_in_source = (
                match.source_start <= int(previous["source_end"]) + 200
                and int(previous["source_start"]) <= match.source_end + 200
            )
            if same_source and same_type and adjacent_words and close_in_source:
                previous["word_end"] = max(int(previous["word_end"]), word_end)
                previous["source_start"] = min(
                    int(previous["source_start"]), match.source_start
                )
                previous["source_end"] = max(
                    int(previous["source_end"]), match.source_end
                )
                if match.confidence > float(previous["confidence"]):
                    previous["confidence"] = match.confidence
                    previous["match"] = match
                continue
        merged.append(
            {
                "word_start": word_start,
                "word_end": word_end,
                "source_start": match.source_start,
                "source_end": match.source_end,
                "confidence": match.confidence,
                "match": match,
            }
        )

    kept = [
        segment
        for segment in merged
        if int(segment["word_end"]) - int(segment["word_start"])
        >= max(1, cfg.min_passage_words)
    ]
    kept.sort(key=lambda segment: int(segment["word_start"]))
    if len(kept) > max(1, cfg.max_passages):
        top = sorted(kept, key=lambda segment: -float(segment["confidence"]))
        kept = sorted(top[: cfg.max_passages], key=lambda segment: int(segment["word_start"]))

    passages: list[MatchedPassage] = []
    matched_words = 0
    matched_word_chars = 0
    by_type: dict[str, int] = {}

    for number, segment in enumerate(kept, start=1):
        match: RawMatch = segment["match"]  # type: ignore[assignment]
        word_start = int(segment["word_start"])
        word_end = int(segment["word_end"])
        if word_end <= word_start:
            continue

        char_start = tokens[word_start].start
        char_end = tokens[word_end - 1].end
        source = sources.get(match.source_id)
        source_start, source_end = _source_span(match, char_start, char_end, source)

        submission_text = clean_quote(submission.raw_slice(char_start, char_end))
        source_text = (
            clean_quote(source.raw_slice(source_start, source_end)) if source else ""
        )
        segment_chars = sum(
            max(0, token.end - token.start) for token in tokens[word_start:word_end]
        )

        passages.append(
            MatchedPassage(
                index=number,
                match_type=match.match_type,
                confidence=round(float(segment["confidence"]), 3),
                submission_text=submission_text,
                submission_char_start=char_start,
                submission_char_end=char_end,
                submission_line=submission.line_number(char_start),
                source_id=match.source_id,
                source_title=match.source_title,
                source_citation=match.source_citation,
                source_text=source_text,
                source_char_start=source_start,
                source_char_end=source_end,
                source_line=source.line_number(source_start) if source else 0,
                note=match.note,
                source_url=source.url if source else "",
                source_category=source.category if source else "",
                source_publication_date=source.publication_date if source else "",
                source_retrieved_at=source.retrieved_at if source else "",
            )
        )
        matched_words += word_end - word_start
        matched_word_chars += segment_chars
        by_type[match.match_type] = by_type.get(match.match_type, 0) + segment_chars

    matched_percentage = (
        round(matched_word_chars / total_word_chars * 100.0, 2)
        if total_word_chars
        else 0.0
    )

    warnings: list[str] = []
    if not passages:
        warnings.append(
            "No passage reached the configured thresholds. This means nothing was "
            "found in the compared sources; it does not prove originality."
        )

    summaries = _source_summaries(passages, sources, document_similarities, total_words)

    return AggregationResult(
        matched_words=matched_words,
        total_words=total_words,
        analyzable_word_chars=total_word_chars,
        matched_word_chars=matched_word_chars,
        matched_percentage=matched_percentage,
        passages=passages,
        sources=summaries,
        warnings=warnings,
        matched_word_chars_by_type=by_type,
    )


def _source_summaries(
    passages: Sequence[MatchedPassage],
    sources: Mapping[str, Document],
    document_similarities: Mapping[str, float],
    total_words: int,
) -> list[SourceSummary]:
    grouped: dict[str, list[MatchedPassage]] = {}
    for passage in passages:
        grouped.setdefault(passage.source_id, []).append(passage)

    summaries: list[SourceSummary] = []
    for source_id, items in grouped.items():
        source = sources.get(source_id)
        words = sum(item.word_count for item in items)
        summaries.append(
            SourceSummary(
                source_id=source_id,
                title=source.title if source else items[0].source_title,
                citation=source.citation if source else items[0].source_citation,
                matched_words=words,
                matched_percentage=(
                    round(words / total_words * 100.0, 2) if total_words else 0.0
                ),
                document_similarity=round(
                    float(document_similarities.get(source_id, 0.0)), 4
                ),
                passages=len(items),
                url=source.url if source else "",
                category=source.category if source else "",
                provider=source.provider if source else "",
                publication_date=source.publication_date if source else "",
                retrieved_at=source.retrieved_at if source else "",
            )
        )

    if not summaries and document_similarities:
        closest = sorted(
            document_similarities.items(), key=lambda pair: -pair[1]
        )[:3]
        for source_id, similarity in closest:
            source = sources.get(source_id)
            summaries.append(
                SourceSummary(
                    source_id=source_id,
                    title=source.title if source else source_id,
                    citation=source.citation if source else "",
                    matched_words=0,
                    matched_percentage=0.0,
                    document_similarity=round(float(similarity), 4),
                    passages=0,
                    url=source.url if source else "",
                    category=source.category if source else "",
                    provider=source.provider if source else "",
                    publication_date=source.publication_date if source else "",
                    retrieved_at=source.retrieved_at if source else "",
                )
            )

    summaries.sort(
        key=lambda summary: (summary.matched_percentage, summary.document_similarity),
        reverse=True,
    )
    return summaries


def _source_span(
    match: RawMatch,
    char_start: int,
    char_end: int,
    source: Document | None,
) -> tuple[int, int]:
    """Source excerpt for a submission span, snapped to whole words."""
    if source is None:
        return match.source_start, match.source_end
    if char_start <= match.submission_start and char_end >= match.submission_end:
        return match.source_start, match.source_end

    submission_span = max(1, match.submission_end - match.submission_start)
    source_span = max(1, match.source_end - match.source_start)
    fraction_start = (char_start - match.submission_start) / submission_span
    fraction_end = (char_end - match.submission_start) / submission_span
    approximate_start = match.source_start + int(round(fraction_start * source_span))
    approximate_end = match.source_start + int(round(fraction_end * source_span))
    return _snap_to_words(source, approximate_start, approximate_end)


def _snap_to_words(source: Document, start: int, end: int) -> tuple[int, int]:
    starts = source.token_starts
    if not starts:
        return start, end
    low = bisect_left(starts, start)
    if low >= len(starts):
        return start, end
    high = max(low + 1, bisect_left(starts, end))
    high = min(high, len(starts))
    return source.tokens[low].start, source.tokens[high - 1].end
