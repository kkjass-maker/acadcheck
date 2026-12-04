"""Aggregation tests: overlap resolution and evidence quotes."""

from acadcheck.config import Settings
from acadcheck.engine.aggregate import aggregate
from acadcheck.engine.types import RawMatch
from acadcheck.models import Document

TEXT = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu."


def _documents():
    submission = Document.from_text("submission", "Draft", TEXT)
    source = Document.from_text("source-1", "Source", TEXT)
    return submission, source


def _match(submission, source, start_word, end_word, match_type, confidence):
    return RawMatch(
        submission_start=submission.tokens[start_word].start,
        submission_end=submission.tokens[end_word - 1].end,
        source_id=source.id,
        source_title=source.title,
        source_citation=source.citation,
        source_start=source.tokens[start_word].start,
        source_end=source.tokens[end_word - 1].end,
        match_type=match_type,
        confidence=confidence,
        note="test match",
    )


def test_overlapping_matches_are_counted_once():
    submission, source = _documents()
    exact = _match(submission, source, 0, 12, "exact_phrase", 1.0)
    tfidf = _match(submission, source, 0, 12, "tfidf", 0.9)
    result = aggregate(
        [exact, tfidf],
        submission,
        {source.id: source},
        {"source-1": 0.9},
        Settings(min_passage_words=3),
    )
    assert len(result.passages) == 1
    assert result.matched_words == 12
    assert result.matched_percentage == 100.0


def test_exact_evidence_wins_the_overlap():
    submission, source = _documents()
    exact = _match(submission, source, 0, 12, "exact_phrase", 1.0)
    tfidf = _match(submission, source, 0, 12, "tfidf", 0.9)
    result = aggregate(
        [tfidf, exact],
        submission,
        {source.id: source},
        {},
        Settings(min_passage_words=3),
    )
    assert result.passages[0].match_type == "exact_phrase"


def test_partial_overlap_is_trimmed_without_double_counting():
    submission, source = _documents()
    exact = _match(submission, source, 0, 6, "exact_phrase", 1.0)
    tfidf = _match(submission, source, 0, 12, "tfidf", 0.9)
    result = aggregate(
        [exact, tfidf],
        submission,
        {source.id: source},
        {},
        Settings(min_passage_words=3),
    )
    assert result.matched_words == 12
    assert result.matched_percentage == 100.0
    assert {passage.match_type for passage in result.passages} == {
        "exact_phrase",
        "tfidf",
    }


def test_short_fragments_are_dropped():
    submission, source = _documents()
    exact = _match(submission, source, 0, 3, "exact_phrase", 1.0)
    tfidf = _match(submission, source, 3, 12, "tfidf", 0.9)
    result = aggregate(
        [exact, tfidf],
        submission,
        {source.id: source},
        {},
        Settings(min_passage_words=5),
    )
    assert [passage.match_type for passage in result.passages] == ["tfidf"]
    assert result.matched_words == 9


def test_quotes_use_original_wording():
    raw = "Alpha  beta\ngamma delta epsilon zeta eta theta iota kappa lambda mu."
    submission = Document.from_text("submission", "Draft", raw)
    source = Document.from_text("source-1", "Source", raw.lower())
    match = RawMatch(
        submission_start=0,
        submission_end=len(submission.norm.text),
        source_id=source.id,
        source_title=source.title,
        source_citation=source.citation,
        source_start=0,
        source_end=len(source.norm.text),
        match_type="exact_phrase",
        confidence=1.0,
        note="test",
    )
    result = aggregate(
        [match],
        submission,
        {source.id: source},
        {},
        Settings(min_passage_words=3),
    )
    passage = result.passages[0]
    assert passage.submission_text.startswith("Alpha beta")
    assert "\n" not in passage.submission_text
    assert passage.source_text.startswith("alpha beta")


def test_empty_result_carries_explanation():
    submission, source = _documents()
    result = aggregate(
        [],
        submission,
        {source.id: source},
        {"source-1": 0.1},
        Settings(),
    )
    assert result.passages == []
    assert result.warnings
    assert result.matched_percentage == 0.0
    assert result.sources[0].source_id == "source-1"
