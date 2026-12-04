"""PDF report export tests."""

import json

from acadcheck.config import SAMPLE_DIR, Settings
from acadcheck.engine import analyze
from acadcheck.models import Document, ProviderRunStats
from acadcheck.reporting.pdf_report import build_report_pdf


def _result(no_matches: bool = False):
    source_path = SAMPLE_DIR / "sources" / "urban_heat.txt"
    submission_path = SAMPLE_DIR / "submissions" / "submission_partial_copy.txt"
    if no_matches:
        submission_path = SAMPLE_DIR / "submissions" / "submission_original.txt"
    source = Document.from_text(
        "source-1", "Urban heat", source_path.read_text(encoding="utf-8")
    )
    submission = Document.from_text(
        "submission", "Cooling", submission_path.read_text(encoding="utf-8")
    )
    result = analyze(submission, [source], Settings(semantic_enabled=False))
    # Exercise the per-provider table with one provider that failed.
    result.provider_stats = [
        ProviderRunStats(
            "semantic_scholar", "Semantic Scholar", 3, 12, 1, "HTTP 429 (rate limit)"
        ),
        ProviderRunStats("crossref", "Crossref", 3, 9, 0, ""),
    ]
    return result


def test_pdf_has_header_and_evidence():
    pdf = build_report_pdf(_result())
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 5_000
    assert b"AcadCheck" in pdf


def test_pdf_renders_without_matches():
    pdf = build_report_pdf(_result(no_matches=True))
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 2_000


def test_result_serialises_round_trip():
    result = _result()
    restored = type(result).from_dict(json.loads(json.dumps(result.to_dict())))
    assert restored.submission_title == result.submission_title
    assert restored.matched_percentage == result.matched_percentage
    assert len(restored.passages) == len(result.passages)
    assert restored.passages[0].note == result.passages[0].note


def test_reports_saved_before_field_removal_still_load():
    payload = _result().to_dict()
    payload["discovered"] = [
        {
            "title": "Unread lead",
            "url": "https://example.com/lead",
            "snippet": "a snippet from the old schema",
            "provider": "crossref",
            "verified": False,
            "overlap_words": 0,
            "note": "Not read: HTTP 403 (access restricted or paywalled)",
            "category": "general",
            "retrieved": False,
            "retrieved_at": "",
            "publication_date": "",
        }
    ]

    restored = type(_result()).from_dict(payload)

    assert restored.discovered[0].title == "Unread lead"
    assert restored.discovered[0].provider == "crossref"
    assert not hasattr(restored.discovered[0], "snippet")
