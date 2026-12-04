"""Focused search queries built from a submission's own passages.

Searching a whole document as one query is both ineffective and abusive to the
APIs. Instead the submission is grouped into sentence chunks, the most
distinctive sentence in each chunk supplies a short quoted phrase, and the
resulting queries are de-duplicated.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Settings
from ..models import Document

__all__ = ["SearchQuery", "build_search_queries"]

# Filler that carries little search signal.
_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does for from had
    has have he her his how if in into is it its may more most must not of on
    or our out over should so some such than that the their them then there
    these they this those through to under up use used using was we were what
    when where which while who will with would you your also however therefore
    thus among between during within without about above after again against
    because before below both each few further here once only other same too
    very just many much one two three first second third paper study research
    results result approach method methods
    """.split()
)

_MIN_PHRASE_WORDS = 5


@dataclass(frozen=True)
class SearchQuery:
    text: str
    section: int
    char_start: int
    char_end: int
    word_count: int


def _distinctiveness(words: tuple[str, ...]) -> int:
    return sum(1 for word in words if word not in _STOPWORDS and len(word) > 2)


def _phrase(sentence_words: tuple[str, ...], limit: int) -> tuple[str, ...]:
    words = list(sentence_words[:limit])
    while words and words[0] in _STOPWORDS:
        words.pop(0)
    while words and words[-1] in _STOPWORDS:
        words.pop()
    return tuple(words)


def _chunks(submission: Document, target_words: int):
    chunk: list = []
    words = 0
    for sentence in submission.sentences:
        chunk.append(sentence)
        words += len(sentence.words)
        if words >= target_words:
            yield chunk
            chunk, words = [], 0
    if chunk:
        yield chunk


def build_search_queries(submission: Document, cfg: Settings) -> list[SearchQuery]:
    """Return queries in document order, best query per section first."""
    target = max(10, int(cfg.online_query_group_words))
    phrase_limit = max(_MIN_PHRASE_WORDS, int(cfg.online_query_phrase_words))

    queries: list[SearchQuery] = []
    seen: set[str] = set()

    for section, sentences in enumerate(_chunks(submission, target)):
        best = max(sentences, key=lambda sentence: _distinctiveness(sentence.words))
        words = _phrase(best.words, phrase_limit)
        if len(words) < _MIN_PHRASE_WORDS:
            continue
        text = " ".join(words)
        signature = text.lower()
        if signature in seen:
            continue
        seen.add(signature)
        queries.append(
            SearchQuery(
                text=text,
                section=section,
                char_start=best.start,
                char_end=best.end,
                word_count=len(words),
            )
        )

    return queries
