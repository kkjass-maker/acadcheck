"""Shared HTTP helpers for online discovery.

A request is retried a bounded number of times, with exponential backoff, when
a provider reports a rate limit (HTTP 429), a transitive server error or a
timeout. Client errors such as 403 or 404 are returned immediately: a second
attempt would not change the answer.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "DEFAULT_BACKOFF_SECONDS",
    "DEFAULT_RETRIES",
    "MAX_JSON_BYTES",
    "MAX_PAGE_BYTES",
    "RawResponse",
    "SearchError",
    "canonical_url",
    "is_http_url",
    "request_json",
    "request_page",
]

DEFAULT_USER_AGENT = (
    "AcadCheck/0.2 (academic similarity research tool; respects robots.txt)"
)
MAX_JSON_BYTES = 2_000_000
MAX_PAGE_BYTES = 5_000_000
_TRACKING_PARAMS = ("utm_", "gclid", "fbclid", "mc_cid", "mc_eid", "ref_src")

# Rate limits and errors that may clear on their own.
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_RETRIES = 2
DEFAULT_BACKOFF_SECONDS = 1.5
MAX_BACKOFF_SECONDS = 30.0


class SearchError(RuntimeError):
    """A provider or page request could not be completed."""


def is_http_url(url: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in {"http", "https"} and bool(parts.netloc)


def canonical_url(url: str) -> str:
    """Normalise a URL for de-duplication (never invents a different page)."""
    try:
        parts = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return url.strip()
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        return url.strip()

    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parts.path.rstrip("/") or "/"

    kept = [
        (key, value)
        for key, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith(_TRACKING_PARAMS)
    ]
    query = urllib.parse.urlencode(sorted(kept))
    rebuilt = urllib.parse.urlunsplit(
        (parts.scheme.lower(), host, path, query, "")
    )
    return rebuilt


@dataclass
class RawResponse:
    ok: bool
    status: int
    url: str
    content_type: str
    data: bytes
    error: str = ""


def _headers(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    return {"User-Agent": DEFAULT_USER_AGENT, **(extra or {})}


def _retry_after_seconds(headers: Mapping[str, str] | None) -> float | None:
    """Honour a numeric ``Retry-After`` when the server sends one."""
    if not headers:
        return None
    try:
        seconds = float(str(headers.get("Retry-After") or "").strip())
    except (TypeError, ValueError):
        return None
    return min(MAX_BACKOFF_SECONDS, max(0.0, seconds))


def _retry_delay(
    attempt: int, backoff: float, headers: Mapping[str, str] | None = None
) -> float:
    """Exponential backoff for ``attempt`` (0-based), never longer than a cap."""
    delay = max(0.0, backoff) * (2**attempt)
    retry_after = _retry_after_seconds(headers)
    if retry_after is not None:
        delay = max(delay, retry_after)
    return min(MAX_BACKOFF_SECONDS, delay)


def _budget(retries: int) -> int:
    return max(0, int(retries))


def request_json(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 10.0,
    retries: int = DEFAULT_RETRIES,
    backoff: float = DEFAULT_BACKOFF_SECONDS,
) -> dict[str, Any]:
    """GET/POST a JSON API and return the decoded object.

    Retryable failures are attempted ``retries + 1`` times in total; the last
    error is raised when the budget runs out.
    """
    data = None
    merged = _headers({"Accept": "application/json", **dict(headers or {})})
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        merged["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=data, headers=merged, method="POST" if data else "GET"
    )
    budget = _budget(retries)
    error = SearchError("request failed")

    for attempt in range(budget + 1):
        retry_headers: Mapping[str, str] | None = None
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read(MAX_JSON_BYTES)
        except urllib.error.HTTPError as exc:
            detail = "rate limit" if exc.code == 429 else "provider error"
            error = SearchError(f"HTTP {exc.code} ({detail})")
            if exc.code not in RETRYABLE_STATUSES:
                raise error from exc
            retry_headers = exc.headers
        except urllib.error.URLError as exc:
            error = SearchError(f"unreachable ({exc.reason})")
        except TimeoutError as exc:
            error = SearchError("request timed out")
        except OSError as exc:
            error = SearchError(f"connection failed ({exc.__class__.__name__})")
        else:
            try:
                return json.loads(payload.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                raise SearchError("non-JSON response") from exc

        if attempt < budget:
            time.sleep(_retry_delay(attempt, backoff, retry_headers))

    raise error


def request_page(
    url: str,
    *,
    timeout: float = 12.0,
    max_bytes: int = MAX_PAGE_BYTES,
    user_agent: str = DEFAULT_USER_AGENT,
    retries: int = DEFAULT_RETRIES,
    backoff: float = DEFAULT_BACKOFF_SECONDS,
) -> RawResponse:
    """Fetch a page. Never raises for network problems; the caller decides.

    Rate limits, transient server errors and timeouts are retried; the final
    response (successful or not) is returned.
    """
    if not is_http_url(url):
        return RawResponse(False, 0, url, "", b"", "not an http(s) URL")
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": (
                "text/html,application/xhtml+xml,application/pdf,"
                "application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5"
            ),
            "Accept-Encoding": "identity",
            "Accept-Language": "en",
        },
    )
    budget = _budget(retries)
    response: RawResponse | None = None

    for attempt in range(budget + 1):
        retry_headers: Mapping[str, str] | None = None
        try:
            with urllib.request.urlopen(request, timeout=timeout) as handle:
                return RawResponse(
                    ok=True,
                    status=int(getattr(handle, "status", 200) or 200),
                    url=handle.geturl(),
                    content_type=handle.headers.get_content_type(),
                    data=handle.read(max_bytes),
                )
        except urllib.error.HTTPError as exc:
            reason = "rate limited" if exc.code == 429 else f"HTTP {exc.code}"
            if exc.code in {401, 402, 403, 451}:
                reason += " (access restricted or paywalled)"
            response = RawResponse(False, exc.code, url, "", b"", reason)
            if exc.code not in RETRYABLE_STATUSES:
                return response
            retry_headers = exc.headers
        except urllib.error.URLError as exc:
            response = RawResponse(False, 0, url, "", b"", f"unreachable ({exc.reason})")
        except TimeoutError:
            response = RawResponse(False, 0, url, "", b"", "request timed out")
        except OSError as exc:
            response = RawResponse(
                False, 0, url, "", b"", f"connection failed ({exc.__class__.__name__})"
            )

        if attempt < budget:
            time.sleep(_retry_delay(attempt, backoff, retry_headers))

    return response or RawResponse(False, 0, url, "", b"", "request failed")
