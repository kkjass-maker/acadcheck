"""Repository layer: source documents, saved analyses and stored settings.

The detection engine never touches the database; this module is the only place
that reads or writes SQLite rows.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import SAMPLE_DIR, Settings
from .db import Database, utc_now
from .models import AnalysisResult, Document
from .samples import SAMPLE_SOURCES
from .textnorm import count_words, normalize

__all__ = [
    "AnalysisRecord",
    "AnalysisSummaryRow",
    "SourceRecord",
    "add_source",
    "clear_overrides",
    "count_analyses",
    "count_sources",
    "delete_source",
    "effective_settings",
    "get_analysis",
    "get_overrides",
    "get_source",
    "list_analyses",
    "list_sources",
    "load_corpus",
    "save_analysis",
    "seed_sample_corpus",
    "set_overrides",
    "statistics",
]


@dataclass(frozen=True)
class SourceRecord:
    id: int
    title: str
    author: str
    year: str
    kind: str
    filename: str
    raw_text: str
    word_count: int
    fingerprint: str
    created_at: str

    @property
    def citation(self) -> str:
        parts = [self.author] if self.author else []
        if self.year:
            parts.append(f"({self.year})")
        return " ".join(parts) if parts else "Unattributed source"

    @classmethod
    def from_row(cls, row: Any) -> "SourceRecord":
        return cls(
            id=int(row["id"]),
            title=row["title"],
            author=row["author"],
            year=row["year"],
            kind=row["kind"],
            filename=row["filename"],
            raw_text=row["raw_text"],
            word_count=int(row["word_count"]),
            fingerprint=row["fingerprint"],
            created_at=row["created_at"],
        )


@dataclass(frozen=True)
class AnalysisSummaryRow:
    id: int
    title: str
    filename: str
    matched_percentage: float
    corpus_size: int
    passage_count: int
    created_at: str

    @property
    def label(self) -> str:
        stamp = self.created_at[:16].replace("T", " ")
        return f"#{self.id} · {self.title} · {self.matched_percentage:.1f}% · {stamp}"


@dataclass(frozen=True)
class AnalysisRecord:
    id: int
    title: str
    filename: str
    raw_text: str
    matched_percentage: float
    corpus_size: int
    created_at: str
    result: AnalysisResult
    config: dict[str, Any]

    @property
    def label(self) -> str:
        stamp = self.created_at[:16].replace("T", " ")
        return f"#{self.id} · {self.title} · {self.matched_percentage:.1f}% · {stamp}"


# ----------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------
def add_source(
    db: Database,
    *,
    title: str,
    raw_text: str,
    author: str = "",
    year: str = "",
    kind: str = "manual",
    filename: str = "",
) -> int:
    """Add a source; identical text is deduplicated by content fingerprint."""
    clean_title = (title or "").strip() or "Untitled source"
    if count_words(raw_text) < 10:
        raise ValueError("Source text is too short: add at least 10 words.")
    normalized = normalize(raw_text)
    fingerprint = hashlib.sha256(normalized.text.encode("utf-8")).hexdigest()

    with db.session() as connection:
        existing = connection.execute(
            "SELECT id FROM sources WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        if existing is not None:
            return int(existing["id"])
        cursor = connection.execute(
            """
            INSERT INTO sources
                (title, author, year, kind, filename, raw_text, word_count,
                 fingerprint, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_title,
                (author or "").strip(),
                (year or "").strip(),
                kind,
                filename,
                raw_text,
                count_words(raw_text),
                fingerprint,
                utc_now(),
            ),
        )
        return int(cursor.lastrowid)


def list_sources(db: Database) -> list[SourceRecord]:
    with db.session() as connection:
        rows = connection.execute(
            """
            SELECT id, title, author, year, kind, filename, raw_text,
                   word_count, fingerprint, created_at
            FROM sources ORDER BY id DESC
            """
        ).fetchall()
    return [SourceRecord.from_row(row) for row in rows]


def get_source(db: Database, source_id: int) -> SourceRecord | None:
    with db.session() as connection:
        row = connection.execute(
            "SELECT * FROM sources WHERE id = ?", (int(source_id),)
        ).fetchone()
    return None if row is None else SourceRecord.from_row(row)


def delete_source(db: Database, source_id: int) -> bool:
    with db.session() as connection:
        cursor = connection.execute("DELETE FROM sources WHERE id = ?", (int(source_id),))
        return cursor.rowcount > 0


def count_sources(db: Database) -> int:
    with db.session() as connection:
        row = connection.execute("SELECT COUNT(*) AS total FROM sources").fetchone()
    return int(row["total"])


# Normalized documents are reused between Streamlit reruns.
_DOCUMENT_CACHE: dict[tuple[int, str], Document] = {}
_DOCUMENT_CACHE_LIMIT = 64


def load_corpus(db: Database) -> list[Document]:
    """Load every source as a normalized :class:`Document`."""
    documents: list[Document] = []
    for record in list_sources(db):
        key = (record.id, record.fingerprint)
        document = _DOCUMENT_CACHE.get(key)
        if document is None:
            document = Document.from_text(
                doc_id=f"source-{record.id}",
                title=record.title,
                raw=record.raw_text,
                author=record.author,
                year=record.year,
                filename=record.filename,
            )
            if len(_DOCUMENT_CACHE) >= _DOCUMENT_CACHE_LIMIT:
                _DOCUMENT_CACHE.pop(next(iter(_DOCUMENT_CACHE)))
            _DOCUMENT_CACHE[key] = document
        documents.append(document)
    return documents


def seed_sample_corpus(db: Database, sample_dir: Path | None = None) -> int:
    """Seed the bundled sample sources; returns how many were newly added."""
    directory = Path(sample_dir or SAMPLE_DIR) / "sources"
    added = 0
    for entry in SAMPLE_SOURCES:
        path = directory / entry["filename"]
        if not path.is_file():
            continue
        before = count_sources(db)
        add_source(
            db,
            title=entry["title"],
            raw_text=path.read_text(encoding="utf-8"),
            author=entry["author"],
            year=entry["year"],
            kind="sample",
            filename=entry["filename"],
        )
        if count_sources(db) > before:
            added += 1
    return added


# ----------------------------------------------------------------------
# Analyses
# ----------------------------------------------------------------------
def save_analysis(
    db: Database,
    result: AnalysisResult,
    cfg: Settings,
    raw_text: str,
    filename: str = "",
) -> int:
    with db.session() as connection:
        cursor = connection.execute(
            """
            INSERT INTO analyses
                (title, filename, raw_text, matched_percentage, corpus_size,
                 passage_count, result_json, config_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.submission_title,
                filename,
                raw_text,
                result.matched_percentage,
                result.corpus_size,
                len(result.passages),
                json.dumps(result.to_dict(), ensure_ascii=False),
                json.dumps(cfg.matching_thresholds(), ensure_ascii=False),
                result.created_at or utc_now(),
            ),
        )
        return int(cursor.lastrowid)


def list_analyses(db: Database, limit: int = 25) -> list[AnalysisSummaryRow]:
    with db.session() as connection:
        rows = connection.execute(
            """
            SELECT id, title, filename, matched_percentage, corpus_size,
                   passage_count, created_at
            FROM analyses ORDER BY id DESC LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [
        AnalysisSummaryRow(
            id=int(row["id"]),
            title=row["title"],
            filename=row["filename"],
            matched_percentage=float(row["matched_percentage"]),
            corpus_size=int(row["corpus_size"]),
            passage_count=int(row["passage_count"]),
            created_at=row["created_at"],
        )
        for row in rows
    ]


def get_analysis(db: Database, analysis_id: int) -> AnalysisRecord | None:
    with db.session() as connection:
        row = connection.execute(
            "SELECT * FROM analyses WHERE id = ?", (int(analysis_id),)
        ).fetchone()
    if row is None:
        return None
    result = AnalysisResult.from_dict(json.loads(row["result_json"]))
    try:
        config = json.loads(row["config_json"])
    except json.JSONDecodeError:
        config = {}
    return AnalysisRecord(
        id=int(row["id"]),
        title=row["title"],
        filename=row["filename"],
        raw_text=row["raw_text"],
        matched_percentage=float(row["matched_percentage"]),
        corpus_size=int(row["corpus_size"]),
        created_at=row["created_at"],
        result=result,
        config=config,
    )


def count_analyses(db: Database) -> int:
    with db.session() as connection:
        row = connection.execute("SELECT COUNT(*) AS total FROM analyses").fetchone()
    return int(row["total"])


def statistics(db: Database) -> dict[str, float]:
    with db.session() as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS total, AVG(matched_percentage) AS average, MAX(matched_percentage) AS best FROM analyses"
        ).fetchone()
    return {
        "checks": int(row["total"]),
        "average": float(row["average"] or 0.0),
        "best": float(row["best"] or 0.0),
    }


# ----------------------------------------------------------------------
# Settings overrides
# ----------------------------------------------------------------------
def get_overrides(db: Database) -> dict[str, Any]:
    from .config import EDITABLE_FIELDS

    with db.session() as connection:
        rows = connection.execute("SELECT key, value FROM settings").fetchall()
    overrides: dict[str, Any] = {}
    for row in rows:
        key = row["key"]
        if key not in EDITABLE_FIELDS:
            continue
        try:
            overrides[key] = json.loads(row["value"])
        except json.JSONDecodeError:
            continue
    return overrides


def set_overrides(db: Database, updates: dict[str, Any]) -> None:
    from .config import EDITABLE_FIELDS

    stamp = utc_now()
    with db.session() as connection:
        for key, value in updates.items():
            if key not in EDITABLE_FIELDS:
                continue
            connection.execute(
                """
                INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), stamp),
            )


def clear_overrides(db: Database) -> None:
    with db.session() as connection:
        connection.execute("DELETE FROM settings")


def effective_settings(db: Database) -> Settings:
    """Environment settings plus the overrides stored in the database."""
    return Settings.from_env().with_overrides(get_overrides(db))
