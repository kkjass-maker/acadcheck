"""Repository and database tests."""

import pytest

from acadcheck import repository
from acadcheck.config import Settings
from acadcheck.db import Database
from acadcheck.engine import analyze
from acadcheck.models import Document

SOURCE_TEXT = (
    "Coastal survey records show that restored wetlands reduce flood peaks "
    "during spring storms across the delta region. "
) * 3
SUBMISSION_TEXT = (
    "An original opening sentence introduces the topic and frames the question "
    "for the reader. "
    "Coastal survey records show that restored wetlands reduce flood peaks "
    "during spring storms across the delta region. "
    "Further original discussion follows here with enough words to pass the "
    "minimum document length used by this analysis."
)


@pytest.fixture()
def database(tmp_path):
    instance = Database(tmp_path / "test.db")
    instance.initialize()
    return instance


def test_add_and_list_sources(database):
    source_id = repository.add_source(
        database,
        title="Wetlands",
        raw_text=SOURCE_TEXT,
        author="A. Author",
        year="2020",
    )
    assert source_id > 0
    sources = repository.list_sources(database)
    assert len(sources) == 1
    assert sources[0].title == "Wetlands"
    assert sources[0].citation == "A. Author (2020)"


def test_duplicate_sources_are_deduplicated(database):
    first = repository.add_source(database, title="One", raw_text=SOURCE_TEXT)
    second = repository.add_source(database, title="Two", raw_text=SOURCE_TEXT)
    assert first == second
    assert repository.count_sources(database) == 1


def test_short_source_is_rejected(database):
    with pytest.raises(ValueError):
        repository.add_source(database, title="Short", raw_text="Too short.")


def test_delete_source(database):
    source_id = repository.add_source(database, title="Temp", raw_text=SOURCE_TEXT)
    assert repository.delete_source(database, source_id)
    assert repository.count_sources(database) == 0


def test_analysis_round_trip(database):
    repository.add_source(database, title="Wetlands", raw_text=SOURCE_TEXT)
    settings = Settings(min_document_words=20, semantic_enabled=False)
    sources = repository.load_corpus(database)
    submission = Document.from_text("submission", "Draft", SUBMISSION_TEXT)
    result = analyze(submission, sources, settings)

    analysis_id = repository.save_analysis(
        database, result, settings, raw_text=SUBMISSION_TEXT
    )
    record = repository.get_analysis(database, analysis_id)
    assert record is not None
    assert record.result.matched_percentage > 0
    assert record.result.passages[0].submission_text
    assert record.config["tfidf_passage_threshold"] == settings.tfidf_passage_threshold

    rows = repository.list_analyses(database)
    assert rows[0].id == analysis_id
    assert rows[0].passage_count == len(result.passages)
    assert repository.statistics(database)["checks"] == 1


def test_overrides_round_trip(database):
    assert repository.get_overrides(database) == {}

    repository.set_overrides(
        database,
        {
            "tfidf_passage_threshold": 0.3,
            "min_passage_words": 5,
            "unknown_key": 1,
        },
    )
    overrides = repository.get_overrides(database)
    assert overrides == {"tfidf_passage_threshold": 0.3, "min_passage_words": 5}

    settings = repository.effective_settings(database)
    assert settings.tfidf_passage_threshold == 0.3
    assert settings.min_passage_words == 5

    repository.clear_overrides(database)
    assert repository.get_overrides(database) == {}
