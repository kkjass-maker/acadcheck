"""TF-IDF matcher tests."""

from acadcheck.config import Settings
from acadcheck.engine.tfidf import document_similarities, tfidf_matches
from acadcheck.models import Document


def _documents():
    source = Document.from_text(
        "source-1",
        "Wetlands",
        "Restored wetlands significantly reduce flood peaks during spring storms "
        "in the delta region.",
    )
    other = Document.from_text(
        "source-2",
        "Attention",
        "Sparse attention patterns lower the memory cost of training transformer "
        "language models.",
    )
    submission = Document.from_text(
        "submission",
        "Draft",
        "Wetland restoration sharply lowers flood peaks in spring storms across "
        "the delta region.",
    )
    return source, other, submission


def test_detects_sentence_with_shared_vocabulary():
    source, other, submission = _documents()
    settings = Settings(tfidf_passage_threshold=0.25, tfidf_min_sentence_words=5)
    matches = tfidf_matches([source, other], submission, settings)
    assert matches
    assert matches[0].match_type == "tfidf"
    assert matches[0].source_id == "source-1"
    assert matches[0].confidence >= 0.25


def test_threshold_suppresses_matches():
    source, other, submission = _documents()
    settings = Settings(tfidf_passage_threshold=0.99, tfidf_min_sentence_words=5)
    assert tfidf_matches([source, other], submission, settings) == []


def test_short_sentences_are_ignored():
    source, other, submission = _documents()
    settings = Settings(tfidf_min_sentence_words=30)
    assert tfidf_matches([source, other], submission, settings) == []


def test_document_similarity_ranks_related_source_first():
    source, other, submission = _documents()
    similarities = document_similarities([source, other], submission, Settings())
    assert similarities["source-1"] > similarities["source-2"]
