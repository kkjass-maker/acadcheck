"""Extraction and upload validation tests."""

import io

import pytest

from acadcheck.extraction import (
    FileTooLarge,
    InvalidFile,
    ScannedDocumentError,
    UnsupportedFileType,
    extract_document,
)


def test_extracts_utf8_text():
    extracted = extract_document("notes.txt", "Plain text with a résumé.".encode("utf-8"))
    assert extracted.kind == "TXT"
    assert "résumé" in extracted.text
    assert extracted.warnings == ()


def test_decodes_cp1252_with_warning():
    extracted = extract_document("old.txt", "Café résumé".encode("cp1252"))
    assert extracted.warnings


def test_rejects_unsupported_extension():
    with pytest.raises(UnsupportedFileType):
        extract_document("essay.md", b"# heading")


def test_rejects_oversized_file():
    with pytest.raises(FileTooLarge):
        extract_document("big.txt", b"x" * 2048, max_mb=0.001)


def test_rejects_fake_pdf():
    with pytest.raises(InvalidFile):
        extract_document("paper.pdf", b"this is not a pdf")


def test_rejects_fake_docx():
    with pytest.raises(InvalidFile):
        extract_document("paper.docx", b"this is not a docx")


def test_extracts_real_pdf():
    fitz = pytest.importorskip("fitz")
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "This is a real PDF page with extractable text.")
    data = pdf.tobytes()
    pdf.close()

    extracted = extract_document("paper.pdf", data)
    assert "extractable text" in extracted.text
    assert extracted.page_count == 1


def test_rejects_scanned_pdf():
    fitz = pytest.importorskip("fitz")
    pdf = fitz.open()
    page = pdf.new_page()
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 80, 80))
    page.insert_image(page.rect, pixmap=pixmap)
    data = pdf.tobytes()
    pdf.close()

    with pytest.raises(ScannedDocumentError):
        extract_document("scan.pdf", data)


def test_extracts_docx():
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_heading("Chapter one", level=1)
    document.add_paragraph("A paragraph written for the extraction test.")
    buffer = io.BytesIO()
    document.save(buffer)

    extracted = extract_document("chapter.docx", buffer.getvalue())
    assert "extraction test" in extracted.text
    assert extracted.kind == "DOCX"


def test_truncates_long_text():
    extracted = extract_document(
        "long.txt", ("word " * 100).encode("utf-8"), max_chars=40
    )
    assert extracted.truncated
    assert len(extracted.text) <= 40
