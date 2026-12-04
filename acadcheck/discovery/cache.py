"""SQLite-backed response cache for search results and fetched pages.

The cache keeps repeated checks from hammering public APIs and websites. It is
time-limited and keyed by an exact request signature; a stale entry is ignored
and replaced, never served as if it were fresh.
"""

from __future__ import annotations

import json
import time
from typing import Any

from ..config import Settings
from ..db import Database

__all__ = ["ResponseCache"]


class ResponseCache:
    def __init__(self, database: Database, ttl_seconds: float, enabled: bool = True) -> None:
        self.database = database
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.enabled = enabled

    @classmethod
    def for_settings(cls, cfg: Settings) -> "ResponseCache":
        database = Database(cfg.db_path)
        database.initialize()
        return cls(database, cfg.cache_ttl_hours * 3600.0, enabled=cfg.cache_enabled)

    # ------------------------------------------------------------------
    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        cutoff = time.time() - self.ttl_seconds
        with self.database.session() as connection:
            row = connection.execute(
                "SELECT value, created_at FROM http_cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None or float(row["created_at"]) < cutoff:
            return None
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return None

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        payload = json.dumps(value, ensure_ascii=False)
        now = time.time()
        cutoff = now - self.ttl_seconds
        with self.database.session() as connection:
            connection.execute(
                """
                INSERT INTO http_cache (key, value, created_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    created_at = excluded.created_at
                """,
                (key, payload, now),
            )
            connection.execute("DELETE FROM http_cache WHERE created_at < ?", (cutoff,))

    def clear(self) -> None:
        with self.database.session() as connection:
            connection.execute("DELETE FROM http_cache")
