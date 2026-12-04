"""SQLite persistence for the source repository, saved analyses and settings."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

__all__ = ["Database", "SCHEMA", "utc_now"]


def utc_now() -> str:
    """Timestamp string stored with every record."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL,
    author      TEXT    NOT NULL DEFAULT '',
    year        TEXT    NOT NULL DEFAULT '',
    kind        TEXT    NOT NULL DEFAULT 'manual',
    filename    TEXT    NOT NULL DEFAULT '',
    raw_text    TEXT    NOT NULL,
    word_count  INTEGER NOT NULL,
    fingerprint TEXT    NOT NULL,
    created_at  TEXT    NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_sources_fingerprint
    ON sources (fingerprint);

CREATE TABLE IF NOT EXISTS analyses (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    title              TEXT    NOT NULL,
    filename           TEXT    NOT NULL DEFAULT '',
    raw_text           TEXT    NOT NULL,
    matched_percentage REAL    NOT NULL,
    corpus_size        INTEGER NOT NULL DEFAULT 0,
    passage_count      INTEGER NOT NULL DEFAULT 0,
    result_json        TEXT    NOT NULL,
    config_json        TEXT    NOT NULL,
    created_at         TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS http_cache (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


class Database:
    """Thin SQLite wrapper; one short-lived connection per unit of work."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create the schema when it does not exist yet (idempotent)."""
        with self.session() as connection:
            connection.executescript(SCHEMA)
