"""Semantic matcher tests using a fake embedding model.

The optional ``sentence-transformers`` package is never needed here: a stand-in
``SentenceTransformer`` returns hand-made unit vectors, so similarity scores,
passage grouping and the missing-package path are all deterministic.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

import acadcheck.engine.semantic as semantic
from acadcheck.config import Settings
from acadcheck.engine import analyze
from acadcheck.models import Document

SOURCE_SENTENCES = [
    "Surface temperatures in mid-size cities increasingly exceed the surrounding countryside.",
    "Rooftop gardens and reflective coatings lower indoor temperatures during summer heat waves.",
    "Regional planning agencies allocate cooling budgets across several municipal districts.",
]
SUBMISSION_SENTENCES = [
    "The centres of growing cities are warmer than the countryside around them.",
    "Green roofs and pale surfaces keep buildings cooler when summer heat arrives.",
    "Municipal planners divide cooling funding between districts in the region.",
]

SOURCE_TEXT = " ".join(SOURCE_SENTENCES)
SUBMISSION_TEXT = " ".join(SUBMISSION_SENTENCES)


class _FakeModel:
    """Returns the pre-assigned vector for each input sentence."""

    def __init__(self, vectors: dict[str, tuple[float, ...]]) -> None:
        self.vectors = vectors

    def encode(self, texts, **kwargs):
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


@pytest.fixture(autouse=True)
def _isolate_model_cache():
    """The model cache is keyed by name, so fake models must not leak."""
    semantic._MODEL_CACHE.clear()
    yield
    semantic._MODEL_CACHE.clear()


def _documents() -> tuple[Document, Document]:
    submission = Document.from_text("submission", "Draft", SUBMISSION_TEXT)
    source = Document.from_text("source-1", "Source", SOURCE_TEXT)
    return submission, source


def _install_fake(monkeypatch, vectors: dict[str, tuple[float, ...]]) -> None:
    model = _FakeModel(vectors)
    module = types.SimpleNamespace(
        SentenceTransformer=lambda name, device=None: model
    )
    monkeypatch.setattr(
        semantic, "importlib", types.SimpleNamespace(import_module=lambda name: module)
    )


def _raise_missing(name):
    raise ModuleNotFoundError(f"No module named '{name}'")


def _block_package(monkeypatch) -> None:
    """Make the optional package look uninstalled for one test."""
    monkeypatch.setattr(
        semantic, "importlib", types.SimpleNamespace(import_module=_raise_missing)
    )


def test_consecutive_sentences_become_one_passage(monkeypatch):
    _install_fake(
        monkeypatch,
        {
            SUBMISSION_SENTENCES[0]: (1.0, 0.0, 0.0, 0.0),
            SUBMISSION_SENTENCES[1]: (0.0, 1.0, 0.0, 0.0),
            SUBMISSION_SENTENCES[2]: (0.0, 0.0, 1.0, 0.0),
            SOURCE_SENTENCES[0]: (1.0, 0.0, 0.0, 0.0),
            SOURCE_SENTENCES[1]: (0.0, 1.0, 0.0, 0.0),
            SOURCE_SENTENCES[2]: (0.0, 0.0, 0.0, 1.0),
        },
    )
    submission, source = _documents()

    matches, status = semantic.semantic_matches([source], submission, Settings())

    assert status.startswith("ran with")
    assert len(matches) == 1
    passage = matches[0]
    assert passage.match_type == "semantic"
    assert passage.confidence == 1.0
    assert "2 sentence(s)" in passage.note
    assert passage.submission_start == submission.sentences[0].start
    assert passage.submission_end == submission.sentences[1].end
    assert passage.source_start == source.sentences[0].start
    assert passage.source_end == source.sentences[1].end


def test_matches_on_separate_source_sentences_stay_separate(monkeypatch):
    _install_fake(
        monkeypatch,
        {
            SUBMISSION_SENTENCES[0]: (1.0, 0.0, 0.0, 0.0),
            SUBMISSION_SENTENCES[1]: (0.0, 0.0, 1.0, 0.0),
            SUBMISSION_SENTENCES[2]: (0.0, 0.0, 0.0, 1.0),
            SOURCE_SENTENCES[0]: (1.0, 0.0, 0.0, 0.0),
            SOURCE_SENTENCES[1]: (0.0, 1.0, 0.0, 0.0),
            SOURCE_SENTENCES[2]: (0.0, 0.0, 1.0, 0.0),
        },
    )
    submission, source = _documents()

    matches, _ = semantic.semantic_matches([source], submission, Settings())

    assert len(matches) == 2
    assert matches[0].source_start == source.sentences[0].start
    assert matches[1].source_start == source.sentences[2].start


def test_threshold_suppresses_weak_matches(monkeypatch):
    # A single pair with a cosine of exactly 0.6.
    _install_fake(
        monkeypatch,
        {
            SUBMISSION_SENTENCES[0]: (0.6, 0.8, 0.0, 0.0),
            SOURCE_SENTENCES[0]: (1.0, 0.0, 0.0, 0.0),
        },
    )
    submission = Document.from_text("submission", "Draft", SUBMISSION_SENTENCES[0])
    source = Document.from_text("source-1", "Source", SOURCE_SENTENCES[0])

    strict, strict_status = semantic.semantic_matches(
        [source], submission, Settings(semantic_threshold=0.75)
    )
    relaxed, _ = semantic.semantic_matches(
        [source], submission, Settings(semantic_threshold=0.5)
    )

    assert strict == []
    assert "no pair reached the threshold" in strict_status
    assert len(relaxed) == 1
    assert relaxed[0].confidence == pytest.approx(0.6)


def test_missing_package_is_reported_not_faked(monkeypatch):
    _block_package(monkeypatch)
    submission, source = _documents()

    matches, status = semantic.semantic_matches([source], submission, Settings())
    available, message = semantic.semantic_availability("any-model")

    assert matches == []
    assert status.startswith("unavailable: sentence-transformers is not installed")
    assert available is False
    assert "not installed" in message


def test_analysis_still_produces_evidence_without_the_package(monkeypatch):
    _block_package(monkeypatch)
    # Identical long text guarantees exact matches through the other detectors.
    text = " ".join([SOURCE_TEXT] * 2)
    submission = Document.from_text("submission", "Draft", text)
    source = Document.from_text("source-1", "Source", text)

    result = analyze(submission, [source], Settings(), include_semantic=True)

    assert result.semantic_status.startswith("unavailable")
    assert any(passage.match_type == "exact_phrase" for passage in result.passages)
