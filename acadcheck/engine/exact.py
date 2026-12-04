"""Exact phrase matching against the local source repository.

Approach: word n-gram fingerprints. Every submission n-gram is looked up in an
inverted index of source n-grams; consecutive hits on the same diagonal are
extended into maximal runs, then verified token-by-token so a hash collision
can never produce a false match.

Very common n-grams (more than ``exact_max_postings`` occurrences) are skipped
because they are boilerplate such as formulaic academic phrasing.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from ..config import Settings
from ..models import MATCH_EXACT, Document
from .types import RawMatch

__all__ = ["ExactMatcher"]


class ExactMatcher:
    def __init__(self, sources: Sequence[Document], cfg: Settings) -> None:
        self.ngram = max(2, int(cfg.exact_ngram_words))
        self.min_words = max(1, int(cfg.min_exact_phrase_words))
        self.max_postings = max(2, int(cfg.exact_max_postings))
        self._index: dict[tuple[str, ...], list[tuple[str, int]]] = defaultdict(list)
        self._docs: dict[str, Document] = {doc.id: doc for doc in sources}

        for document in sources:
            words = [token.text for token in document.tokens]
            for position in range(max(0, len(words) - self.ngram + 1)):
                key = tuple(words[position : position + self.ngram])
                self._index[key].append((document.id, position))

    def match(self, submission: Document) -> list[RawMatch]:
        words = [token.text for token in submission.tokens]
        if len(words) < self.ngram:
            return []

        pairs: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for position in range(len(words) - self.ngram + 1):
            postings = self._index.get(tuple(words[position : position + self.ngram]))
            if not postings or len(postings) > self.max_postings:
                continue
            for source_id, source_position in postings:
                pairs[source_id].append((position, source_position))

        matches: list[RawMatch] = []
        for source_id, positions in pairs.items():
            positions.sort()
            runs: list[list[int]] = []
            for submission_position, source_position in positions:
                if runs:
                    last = runs[-1]
                    if (
                        submission_position == last[0] + last[2]
                        and source_position == last[1] + last[2]
                    ):
                        last[2] += 1
                        continue
                runs.append([submission_position, source_position, 1])

            source = self._docs[source_id]
            for submission_position, source_position, length in runs:
                token_count = length + self.ngram - 1
                if token_count < self.min_words:
                    continue
                if not self._verify(words, submission_position, source, source_position, token_count):
                    continue

                submission_start = submission.tokens[submission_position].start
                submission_end = submission.tokens[submission_position + token_count - 1].end
                source_start = source.tokens[source_position].start
                source_end = source.tokens[source_position + token_count - 1].end

                matches.append(
                    RawMatch(
                        submission_start=submission_start,
                        submission_end=submission_end,
                        source_id=source.id,
                        source_title=source.title,
                        source_citation=source.citation,
                        source_start=source_start,
                        source_end=source_end,
                        match_type=MATCH_EXACT,
                        confidence=1.0,
                        note=(
                            f"{token_count}-word phrase matched verbatim "
                            "(identical wording and order)."
                        ),
                    )
                )
        return matches

    @staticmethod
    def _verify(
        words: Sequence[str],
        start: int,
        source: Document,
        source_start: int,
        token_count: int,
    ) -> bool:
        for offset in range(token_count):
            if words[start + offset] != source.tokens[source_start + offset].text:
                return False
        return True
