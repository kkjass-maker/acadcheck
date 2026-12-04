"""Online source discovery: providers, queries, caching and retrieval."""

from .cache import ResponseCache
from .categorize import categorize_source
from .http import SearchError, canonical_url, is_http_url
from .pipeline import OnlineResult, run_online_search
from .providers import (
    ACADEMIC_PROVIDERS,
    PROVIDERS,
    WEB_PROVIDERS,
    SearchHit,
    SearchProvider,
    resolve_providers,
)
from .queries import SearchQuery, build_search_queries

__all__ = [
    "ACADEMIC_PROVIDERS",
    "OnlineResult",
    "PROVIDERS",
    "ResponseCache",
    "SearchError",
    "SearchHit",
    "SearchProvider",
    "SearchQuery",
    "WEB_PROVIDERS",
    "build_search_queries",
    "canonical_url",
    "categorize_source",
    "is_http_url",
    "resolve_providers",
    "run_online_search",
]
