"""Runtime settings for AcadCheck.

Every matching threshold and online-search limit is configurable. Precedence
(lowest to highest):

1. Defaults declared on :class:`Settings`.
2. Environment variables prefixed with ``ACADCHECK_`` (optionally read
   from a ``.env`` file at the project root).
3. Values stored in the SQLite ``settings`` table by the Settings page.

API credentials are read *only* from the environment. They are never written to
the database, to a report, or to a log line.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "acadcheck.db"
SAMPLE_DIR = DEFAULT_DATA_DIR / "samples"

# Settings the UI may persist in the database (secrets are excluded).
EDITABLE_FIELDS = (
    "exact_ngram_words",
    "min_exact_phrase_words",
    "tfidf_passage_threshold",
    "semantic_threshold",
    "min_passage_words",
    "max_passages",
    "semantic_enabled",
    "online_max_queries",
    "online_results_per_provider",
    "online_max_fetch",
    "online_expand_queries",
    "online_min_page_words",
    "online_providers",
    "cache_enabled",
    "cache_ttl_hours",
)

_TRUE_VALUES = {"1", "true", "yes", "on"}

# Environment names that do not follow the ACADCHECK_<FIELD_NAME> convention.
_ENV_NAMES = {
    "semantic_enabled": "ACADCHECK_SEMANTIC",
    "online_enabled": "ACADCHECK_ONLINE",
    "online_timeout_seconds": "ACADCHECK_ONLINE_TIMEOUT",
    "online_delay_seconds": "ACADCHECK_ONLINE_DELAY",
    "search_provider": "ACADCHECK_SEARCH_PROVIDER",
}


def _load_dotenv(path: Path) -> None:
    """Tiny ``.env`` reader (``KEY=VALUE``); real environment wins."""
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(PROJECT_ROOT / ".env")


def _coerce(default: Any, raw: str) -> Any:
    """Convert an environment string to the type of the field's default."""
    if isinstance(default, bool):
        return raw.lower() in _TRUE_VALUES
    if isinstance(default, int):
        return int(float(raw))
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass(frozen=True)
class Settings:
    """Immutable configuration snapshot used by one analysis run."""

    # Storage
    db_path: Path = DEFAULT_DB_PATH
    data_dir: Path = DEFAULT_DATA_DIR

    # Upload validation
    max_file_mb: float = 25.0
    max_text_chars: int = 400_000
    min_document_words: int = 50

    # Evidence aggregation
    min_passage_words: int = 8
    max_passages: int = 200

    # Exact phrase matching
    exact_ngram_words: int = 6
    min_exact_phrase_words: int = 6
    exact_max_postings: int = 40

    # TF-IDF sentence comparison
    tfidf_min_sentence_words: int = 8
    tfidf_passage_threshold: float = 0.45
    tfidf_max_source_sentences: int = 6_000

    # Semantic (optional) comparison
    semantic_enabled: bool = True
    # 0.60 was measured on the bundled samples: paraphrases score 0.62-0.66
    # while nothing genuine sits between 0.55 and 0.62.
    semantic_threshold: float = 0.60
    semantic_min_sentence_words: int = 8
    semantic_max_source_sentences: int = 3_000
    semantic_max_submission_sentences: int = 600
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Online source discovery (primary detection mechanism)
    online_enabled: bool = True
    online_providers: str = ""  # comma-separated subset; empty = all available
    online_max_queries: int = 6
    online_results_per_provider: int = 5
    online_max_fetch: int = 10
    online_query_phrase_words: int = 12
    online_query_group_words: int = 40
    online_expand_queries: bool = True
    online_max_expansion: int = 2
    online_delay_seconds: float = 0.5
    online_timeout_seconds: float = 12.0
    # Rate limits (HTTP 429) and timeouts are retried this many extra times
    # with exponential backoff before the provider is reported as failed.
    online_max_retries: int = 2
    online_retry_backoff_seconds: float = 1.5
    online_respect_robots: bool = True
    online_min_page_words: int = 40
    online_contact_email: str = ""
    online_user_agent: str = (
        "AcadCheck/0.2 (academic similarity research tool; respects robots.txt)"
    )

    # Optional web search API (academic APIs need no key)
    search_provider: str = "none"  # none | brave | serper | tavily | generic
    search_api_key: str | None = None
    search_endpoint: str | None = None
    semantic_scholar_api_key: str | None = None

    # Response cache
    cache_enabled: bool = True
    cache_ttl_hours: float = 24.0

    # ------------------------------------------------------------------
    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        values: dict[str, Any] = {}
        for field_info in fields(cls):
            name = field_info.name
            if name in {"db_path", "data_dir"}:
                continue
            variable = _ENV_NAMES.get(name, f"ACADCHECK_{name.upper()}")
            raw = (env.get(variable) or "").strip()
            if not raw:
                continue
            try:
                value = _coerce(field_info.default, raw)
            except (TypeError, ValueError):
                continue
            values[name] = value.lower() if name == "search_provider" else value

        raw_db = (env.get("ACADCHECK_DB_PATH") or "").strip()
        db_path = Path(raw_db).expanduser() if raw_db else DEFAULT_DB_PATH
        return cls(db_path=db_path, data_dir=db_path.parent, **values)

    # ------------------------------------------------------------------
    def with_overrides(self, overrides: Mapping[str, Any]) -> "Settings":
        """Apply stored user overrides, ignoring unknown or invalid values."""
        updates: dict[str, Any] = {}
        for field_info in fields(self):
            name = field_info.name
            if name in {
                "db_path",
                "data_dir",
                "search_api_key",
                "search_endpoint",
                "semantic_scholar_api_key",
            }:
                continue
            if name not in overrides:
                continue
            value = overrides[name]
            current = getattr(self, name)
            try:
                if isinstance(current, bool):
                    if isinstance(value, str):
                        value = value.strip().lower() in _TRUE_VALUES
                    else:
                        value = bool(value)
                elif isinstance(current, int):
                    value = int(float(value))
                elif isinstance(current, float):
                    value = float(value)
                else:
                    value = str(value)
            except (TypeError, ValueError):
                continue
            updates[name] = value
        return replace(self, **updates) if updates else self

    def matching_thresholds(self) -> dict[str, Any]:
        """Thresholds recorded in every report so results are reproducible."""
        return {
            "exact_ngram_words": self.exact_ngram_words,
            "min_exact_phrase_words": self.min_exact_phrase_words,
            "tfidf_passage_threshold": self.tfidf_passage_threshold,
            "semantic_threshold": self.semantic_threshold,
            "min_passage_words": self.min_passage_words,
        }

    @property
    def web_search_configured(self) -> bool:
        return bool(
            self.search_api_key and self.search_provider not in {"", "none"}
        )
