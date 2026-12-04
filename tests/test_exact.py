"""Exact phrase matcher tests."""

from acadcheck.config import Settings
from acadcheck.engine.exact import ExactMatcher
from acadcheck.models import Document

PARAGRAPH = (
    "The coastal survey records show that restored wetlands reduce flood peaks "
    "during spring storms across the delta region."
)


def _source(text: str = PARAGRAPH, doc_id: str = "source-1") -> Document:
    return Document.from_text(
        doc_id, "Coastal study", f"Opening remarks. {text} Closing remarks."
    )


def test_detects_copied_phrase():
    submission = Document.from_text(
        "submission",
        "Draft",
        f"An original opening sentence. {PARAGRAPH} The rest of the draft is original.",
    )
    matches = ExactMatcher([_source()], Settings()).match(submission)
    assert matches
    assert matches[0].match_type == "exact_phrase"
    assert matches[0].confidence == 1.0
    quoted = submission.raw_slice(
        matches[0].submission_start, matches[0].submission_end
    )
    assert "restored wetlands" in quoted


def test_ignores_overlap_shorter_than_threshold():
    phrase = "restored wetlands reduce flood peaks"
    submission = Document.from_text(
        "submission", "Draft", f"{phrase}. Original text follows here."
    )
    assert ExactMatcher([_source()], Settings(min_exact_phrase_words=6)).match(
        submission
    ) == []


def test_matching_is_case_and_punctuation_insensitive():
    copied = (
        "THE COASTAL SURVEY RECORDS, SHOW THAT RESTORED WETLANDS "
        "REDUCE FLOOD PEAKS"
    )
    submission = Document.from_text("submission", "Draft", f"{copied}. Original.")
    assert ExactMatcher([_source()], Settings()).match(submission)


def test_skips_very_common_ngrams():
    documents = [_source(doc_id=f"source-{index}") for index in range(4)]
    submission = Document.from_text("submission", "Draft", f"{PARAGRAPH} and more.")
    settings = Settings(exact_max_postings=2)
    assert ExactMatcher(documents, settings).match(submission) == []


def test_reports_each_repeated_occurrence_once():
    submission = Document.from_text(
        "submission", "Draft", f"{PARAGRAPH} then again {PARAGRAPH}"
    )
    matches = ExactMatcher([_source()], Settings()).match(submission)
    assert len(matches) == 2
    assert matches[0].submission_start != matches[1].submission_start
