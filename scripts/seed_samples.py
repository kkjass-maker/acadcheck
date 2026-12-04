"""Seed the bundled sample corpus and generate demo upload files.

Usage:
    .venv/bin/python -m scripts.seed_samples
    .venv/bin/python -m scripts.seed_samples --reset-db   # clears the local DB first
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acadcheck.config import SAMPLE_DIR, Settings  # noqa: E402
from acadcheck.db import Database  # noqa: E402
from acadcheck.repository import count_sources, seed_sample_corpus  # noqa: E402
from acadcheck.samples import SAMPLE_SUBMISSIONS  # noqa: E402


def _write_pdf(path: Path, title: str, text: str) -> None:
    try:
        import fitz
    except ImportError:
        print("PyMuPDF is not installed; PDF sample files were skipped.")
        return
    pdf = fitz.open()
    page = pdf.new_page()
    rectangle = fitz.Rect(56, 56, 539, 786)
    page.insert_textbox(rectangle, f"{title}\n\n{text}", fontsize=11, fontname="helv")
    pdf.save(str(path))
    pdf.close()


def _write_docx(path: Path, title: str, text: str) -> None:
    try:
        import docx
    except ImportError:
        print("python-docx is not installed; DOCX sample files were skipped.")
        return
    document = docx.Document()
    document.add_heading(title, level=1)
    for paragraph in text.split("\n\n"):
        document.add_paragraph(paragraph.strip())
    document.save(str(path))


def ensure_upload_samples() -> list[Path]:
    """Write PDF and DOCX copies of the demo submissions."""
    directory = SAMPLE_DIR / "submissions"
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for entry in SAMPLE_SUBMISSIONS:
        text_path = directory / entry["filename"]
        if not text_path.is_file():
            continue
        text = text_path.read_text(encoding="utf-8")
        pdf_path = text_path.with_suffix(".pdf")
        docx_path = text_path.with_suffix(".docx")
        _write_pdf(pdf_path, entry["title"], text)
        _write_docx(docx_path, entry["title"], text)
        written.extend([pdf_path, docx_path])
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="delete the local database before seeding (analyses are lost)",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.reset_db and Path(settings.db_path).is_file():
        Path(settings.db_path).unlink()
        print(f"Removed {settings.db_path}")

    database = Database(settings.db_path)
    database.initialize()

    added = seed_sample_corpus(database)
    written = ensure_upload_samples()

    print(f"Sample sources added: {added}")
    print(f"Corpus size: {count_sources(database)}")
    print(f"Database: {settings.db_path}")
    for path in written:
        print(f"Generated: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
