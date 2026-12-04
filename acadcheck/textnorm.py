"""Text normalization with original-offset mapping and sentence segmentation.

Evidence must be quoted from the *original* document, so normalization keeps a
character-level map back into the input string. Detectors compare normalized
text; the report uses the map to quote the user's real wording.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

__all__ = [
    "NormalizedText",
    "Sentence",
    "Token",
    "count_words",
    "normalize",
    "split_sentences",
    "tokenize",
]

_NEWLINE_CHARS = frozenset("\n\r\v\f\x85\u2028\u2029")
_INVISIBLE_CHARS = frozenset("\u200b\u200c\u200d\u2060\ufeff\xad")
_HYPHENS = frozenset("-\u2010\u2011")
_CLOSERS = frozenset("\"'”’)]}")

_SUBSTITUTIONS: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u2032": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
    "\u2033": '"',
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u2007": " ",
    "\u2009": " ",
    "\u200a": " ",
    "\u202f": " ",
    "\u3000": " ",
}

# Unicode word pattern: letters/digits with internal apostrophes or hyphens.
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*(?:-[^\W_]+)*", re.UNICODE)


@dataclass(frozen=True, slots=True)
class Token:
    """A word, with the span it occupies in normalized text."""

    start: int
    end: int
    text: str  # lower-cased, apostrophe-normalized surface form


@dataclass(frozen=True, slots=True)
class Sentence:
    start: int
    end: int
    text: str
    tokens: tuple[Token, ...]

    @property
    def words(self) -> tuple[str, ...]:
        return tuple(token.text for token in self.tokens)


@dataclass(frozen=True)
class NormalizedText:
    """Normalized text plus a map from each normalized char to the raw text."""

    raw: str
    text: str
    index_map: tuple[int, ...]

    def to_raw_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a normalized char range back to the original document."""
        if not self.index_map or not self.text:
            return 0, 0
        start = max(0, min(int(start), len(self.index_map)))
        end = max(start, min(int(end), len(self.index_map)))
        if start >= end:
            position = self.index_map[min(start, len(self.index_map) - 1)]
            return position, position
        return self.index_map[start], self.index_map[end - 1] + 1

    def raw_slice(self, start: int, end: int) -> str:
        raw_start, raw_end = self.to_raw_span(start, end)
        return self.raw[raw_start:raw_end]

    def line_number(self, char_offset: int) -> int:
        raw_start, _ = self.to_raw_span(char_offset, char_offset + 1)
        return self.raw.count("\n", 0, raw_start) + 1


def _substitute(ch: str) -> str:
    replacement = _SUBSTITUTIONS.get(ch)
    if replacement is not None:
        return replacement
    if ch in _INVISIBLE_CHARS:
        return ""
    if ord(ch) < 128:
        return ch
    if ch.isspace():
        return " "
    decomposed = unicodedata.normalize("NFKC", ch)
    if decomposed == ch:
        return unicodedata.normalize("NFC", ch)
    return decomposed


def normalize(raw: str) -> NormalizedText:
    """Normalize whitespace, quotes, dashes and line-break hyphenation."""
    if not raw:
        return NormalizedText(raw="", text="", index_map=())

    out: list[str] = []
    index: list[int] = []
    i, length = 0, len(raw)

    while i < length:
        ch = raw[i]

        # Re-join words split by a line-break hyphen ("recom-\nmendation").
        if ch in _HYPHENS:
            j = i + 1
            while j < length and raw[j] in " \t":
                j += 1
            if j < length and raw[j] in _NEWLINE_CHARS:
                while j < length and (raw[j] in _NEWLINE_CHARS or raw[j] in " \t"):
                    j += 1
                if j < length and raw[j].isalpha():
                    i = j
                    continue

        if ch in _NEWLINE_CHARS:
            if out and out[-1] != "\n":
                out.append("\n")
                index.append(i)
            i += 1
            continue

        if ch.isspace():
            if out and out[-1] not in (" ", "\n"):
                out.append(" ")
                index.append(i)
            i += 1
            continue

        replacement = _substitute(ch)
        if not replacement:
            i += 1
            continue
        for piece in replacement:
            out.append(piece)
            index.append(i)
        i += 1

    start, end = 0, len(out)
    while start < end and out[start] in " \n":
        start += 1
    while end > start and out[end - 1] in " \n":
        end -= 1

    return NormalizedText(
        raw=raw,
        text="".join(out[start:end]),
        index_map=tuple(index[start:end]),
    )


def tokenize(text: str, offset: int = 0) -> tuple[Token, ...]:
    """Split text into word tokens. ``offset`` shifts spans into a parent text."""
    tokens: list[Token] = []
    for match in _WORD_RE.finditer(text):
        surface = match.group(0).lower().replace("’", "'")
        tokens.append(Token(match.start() + offset, match.end() + offset, surface))
    return tuple(tokens)


def _push_sentence(out: list[Sentence], text: str, start: int, end: int) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end <= start:
        return
    body = text[start:end]
    tokens = tokenize(body, offset=start)
    if not tokens:
        return
    out.append(Sentence(start=start, end=end, text=body, tokens=tokens))


def split_sentences(text: str) -> tuple[Sentence, ...]:
    """Split normalized text on sentence punctuation and paragraph breaks."""
    sentences: list[Sentence] = []
    start = 0
    i, length = 0, len(text)

    while i < length:
        ch = text[i]
        if ch == "\n":
            _push_sentence(sentences, text, start, i)
            start = i + 1
            i += 1
            continue
        if ch in ".!?":
            j = i + 1
            while j < length and text[j] in _CLOSERS:
                j += 1
            if j >= length or text[j].isspace():
                _push_sentence(sentences, text, start, j)
                start = j
                i = j
                continue
        i += 1

    _push_sentence(sentences, text, start, length)
    return tuple(sentences)


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))
