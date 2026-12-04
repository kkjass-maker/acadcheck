"""Shared types for the detection engine."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import MatchedPassage, SourceSummary

__all__ = ["AggregationResult", "RawMatch"]


@dataclass(frozen=True, slots=True)
class RawMatch:
    """One candidate match produced by a detector, before overlap resolution.

    Character offsets refer to normalized text; ``Document.raw_slice`` maps
    them back to the original document for quoting.
    """

    submission_start: int
    submission_end: int
    source_id: str
    source_title: str
    source_citation: str
    source_start: int
    source_end: int
    match_type: str
    confidence: float
    note: str


@dataclass
class AggregationResult:
    matched_words: int
    total_words: int
    analyzable_word_chars: int
    matched_word_chars: int
    matched_percentage: float
    passages: list[MatchedPassage]
    sources: list[SourceSummary]
    warnings: list[str]
    matched_word_chars_by_type: dict[str, int] = field(default_factory=dict)
