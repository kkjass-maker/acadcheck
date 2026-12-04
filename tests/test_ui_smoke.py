"""UI smoke tests using Streamlit's AppTest runner.

These run the real app script (including SQLite persistence) headlessly: every
page must render without an exception, and a pasted submission must produce a
saved report.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from acadcheck import repository  # noqa: E402
from acadcheck.config import SAMPLE_DIR  # noqa: E402
from acadcheck.db import Database  # noqa: E402
from acadcheck.ui import pages  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def app(tmp_path, monkeypatch):
    db_path = tmp_path / "ui.db"
    monkeypatch.setenv("ACADCHECK_DB_PATH", str(db_path))
    # Keep the UI tests hermetic: no network calls, no optional model.
    monkeypatch.setenv("ACADCHECK_ONLINE", "off")
    monkeypatch.setenv("ACADCHECK_SEMANTIC", "off")
    database = Database(db_path)
    database.initialize()
    repository.seed_sample_corpus(database)
    pages._database.clear()

    tester = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    tester.run()
    return tester, db_path


def test_every_page_renders_without_exceptions(app):
    tester, _ = app
    assert not tester.exception
    for page in ["New check", "Corpus", "Report", "Settings", "Dashboard"]:
        tester.sidebar.radio[0].set_value(page).run()
        assert not tester.exception, f"{page} raised an exception"


def test_pasted_submission_creates_a_saved_report(app):
    tester, db_path = app
    tester.sidebar.radio[0].set_value("New check").run()
    submission = (SAMPLE_DIR / "submissions" / "submission_partial_copy.txt").read_text(
        encoding="utf-8"
    )
    tester.text_area[0].input(submission)

    run_button = next(
        button for button in tester.button if button.label == "Run similarity check"
    )
    run_button.click().run()

    assert not tester.exception
    analysis_id = tester.session_state["analysis_id"]
    assert analysis_id is not None
    assert tester.session_state["page"] == "Report"

    record = repository.get_analysis(Database(db_path), analysis_id)
    assert record is not None
    assert record.result.matched_percentage > 0
    assert record.result.passages
