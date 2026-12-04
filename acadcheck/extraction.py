"""Document validation and text extraction.

Supported formats: PDF (PyMuPDF), DOCX (python-docx) and plain text.

Image-only ("scanned") PDFs are rejected with a clear explanation instead of
returning empty or invented text. OCR is deliberately out of scope.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, replace
from pathlib import Path

__all__ = [
    "EmptyDocumentError",
    "ExtractedDocument",
    "ExtractionError",
    "FileTooLarge",
    "InvalidFile",
    "ScannedDocumentError",
    "SUPPORTED_EXTENSIONS",
    "UnsupportedFileType",
    "extract_document",
]

SUPPORTED_EXTENSIONS = {".pdf": "PDF", ".docx": "DOCX", ".txt": "TXT"}

_MIN_PDF_TEXT_CHARS = 40


class ExtractionError(Exception):
    """Base class for problems reading an uploaded file."""


class UnsupportedFileType(ExtractionError):
    pass


class FileTooLarge(ExtractionError):
    pass


class InvalidFile(ExtractionError):
    pass


class ScannedDocumentError(ExtractionError):
    pass


class EmptyDocumentError(ExtractionError):
    pass


@dataclass(frozen=True)
class ExtractedDocument:
    filename: str
    kind: str
    text: str
    page_count: int | None = None
    warnings: tuple[str, ...] = ()
    truncated: bool = False


def extract_document(
    filename: str,
    data: bytes,
    *,
    max_mb: float = 25.0,
    max_chars: int = 400_000,
) -> ExtractedDocument:
    """Validate and extract text from one uploaded file."""
    name = Path(filename).name
    extension = Path(name).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        shown = extension or name or "(no extension)"
        raise UnsupportedFileType(
            f"Unsupported file type '{shown}'. Upload a PDF, DOCX or TXT file."
        )
    if not data:
        raise InvalidFile("The uploaded file is empty.")

    size_mb = len(data) / (1024 * 1024)
    if size_mb > max_mb:
        raise FileTooLarge(f"File is {size_mb:.1f} MB; the limit is {max_mb:.0f} MB.")

    if extension == ".pdf":
        document = _extract_pdf(name, data)
    elif extension == ".docx":
        document = _extract_docx(name, data)
    else:
        document = _extract_txt(name, data)

    text = document.text.strip()
    if not text:
        raise EmptyDocumentError(
            f"'{name}' contains no extractable text. OCR is not supported in this build."
        )

    warnings = list(document.warnings)
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
        warnings.append(f"Text was truncated to the first {max_chars:,} characters for analysis.")

    return replace(
        document,
        text=text,
        warnings=tuple(warnings),
        truncated=truncated,
    )


def _extract_pdf(name: str, data: bytes) -> ExtractedDocument:
    if b"%PDF-" not in data[:1024]:
        raise InvalidFile(f"'{name}' does not look like a valid PDF file.")
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - dependency problem
        raise ExtractionError("PyMuPDF is not installed, so PDF files cannot be read.") from exc

    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InvalidFile(f"Could not open '{name}' as a PDF file.") from exc

    try:
        if getattr(pdf, "needs_pass", False):
            raise InvalidFile(
                f"'{name}' is password protected. Remove the protection and upload it again."
            )

        pages: list[str] = []
        empty_pages = 0
        image_pages = 0
        for page in pdf:
            page_text = page.get_text("text") or ""
            pages.append(page_text)
            if not page_text.strip():
                empty_pages += 1
                try:
                    if page.get_images(full=True):
                        image_pages += 1
                except Exception:  # pragma: no cover - defensive
                    pass

        text = "\n\n".join(pages)
        if len(text.strip()) < _MIN_PDF_TEXT_CHARS:
            if image_pages:
                raise ScannedDocumentError(
                    f"'{name}' looks like a scanned PDF: it contains page images but "
                    "almost no extractable text. OCR is not supported in this build. "
                    "Run OCR (for example with Tesseract) and upload the searchable "
                    "version instead."
                )
            raise EmptyDocumentError(f"'{name}' contains no extractable text.")

        warnings: list[str] = []
        page_count = pdf.page_count
        if 0 < empty_pages < page_count:
            warnings.append(
                f"{empty_pages} of {page_count} pages had no extractable text "
                "(they may be scanned images and were skipped)."
            )
        return ExtractedDocument(
            filename=name,
            kind="PDF",
            text=text,
            page_count=page_count,
            warnings=tuple(warnings),
        )
    finally:
        pdf.close()


def _extract_docx(name: str, data: bytes) -> ExtractedDocument:
    if data[:4] != b"PK\x03\x04":
        raise InvalidFile(f"'{name}' does not look like a valid DOCX file.")
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover - dependency problem
        raise ExtractionError("python-docx is not installed, so DOCX files cannot be read.") from exc

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise InvalidFile(f"Could not open '{name}' as a DOCX file.") from exc

    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    text = "\n".join(part for part in parts if part.strip())
    if not text.strip():
        raise EmptyDocumentError(
            f"'{name}' contains no extractable text. Image-only Word files need OCR, "
            "which is not supported in this build."
        )
    return ExtractedDocument(filename=name, kind="DOCX", text=text)


def _extract_txt(name: str, data: bytes) -> ExtractedDocument:
    warnings: list[str] = []
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return ExtractedDocument(
                filename=name, kind="TXT", text=data.decode(encoding), warnings=tuple(warnings)
            )
        except UnicodeDecodeError:
            continue
    try:
        text = data.decode("cp1252")
        warnings.append("File was not valid UTF-8; decoded as Windows-1252.")
        return ExtractedDocument(
            filename=name, kind="TXT", text=text, warnings=tuple(warnings)
        )
    except UnicodeDecodeError:
        pass
    text = data.decode("latin-1")
    warnings.append("File was not valid UTF-8; decoded as Latin-1.")
    return ExtractedDocument(filename=name, kind="TXT", text=text, warnings=tuple(warnings))
