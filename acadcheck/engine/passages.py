"""Grouping matched sentences into readable passages.

TF-IDF and semantic matching both compare submission sentences against source
sentences, and both report the same way: consecutive matched sentences that
come from the same source document, in the same order, form one passage. The
rule lives here so the two detectors cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from ..models import Document
from ..textnorm import Sentence
from .types import RawMatch

__all__ = ["group_sentence_matches"]

# (source document, sentence index within that source, the sentence)
SourceUnit = tuple[Document, int, Sentence]
# (submission sentence index, source unit index, similarity score)
Selection = tuple[int, int, float]


@dataclass
class _Group:
    start_sub: int
    end_sub: int
    start_src: int
    end_src: int
    scores: list[float] = field(default_factory=list)


def group_sentence_matches(
    submission_units: Sequence[Sentence],
    source_units: Sequence[SourceUnit],
    selected: Sequence[Selection],
    *,
    match_type: str,
    note: Callable[[float, int], str],
) -> list[RawMatch]:
    """Turn consecutive sentence matches on one source diagonal into passages."""
    groups: list[_Group] = []
    for position, source_index, score in selected:
        if groups:
            last = groups[-1]
            previous = source_units[last.end_src]
            current = source_units[source_index]
            if (
                position == last.end_sub + 1
                and current[0].id == previous[0].id
                and current[1] == previous[1] + 1
            ):
                last.end_sub = position
                last.end_src = source_index
                last.scores.append(score)
                continue
        groups.append(_Group(position, position, source_index, source_index, [score]))

    matches: list[RawMatch] = []
    for group in groups:
        first_source = source_units[group.start_src]
        last_source = source_units[group.end_src]
        if first_source[0].id != last_source[0].id:
            continue
        confidence = round(sum(group.scores) / len(group.scores), 4)
        sentence_count = group.end_sub - group.start_sub + 1
        source = first_source[0]
        matches.append(
            RawMatch(
                submission_start=submission_units[group.start_sub].start,
                submission_end=submission_units[group.end_sub].end,
                source_id=source.id,
                source_title=source.title,
                source_citation=source.citation,
                source_start=first_source[2].start,
                source_end=last_source[2].end,
                match_type=match_type,
                confidence=confidence,
                note=note(confidence, sentence_count),
            )
        )
    return matches
