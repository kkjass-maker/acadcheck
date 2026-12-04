"""Retrieval and text extraction for discovered pages.

Rules this module enforces:

* robots.txt is consulted before a page is requested; a disallowed page is
  skipped and reported, never fetched anyway.
* Restricted, paywalled or empty pages are skipped with a reason. Their content
  is never guessed or reconstructed from a search snippet.
* Only what a page actually serves is extracted: HTML article text, PDF text or
  XML full text.
"""

from __future__ import annotations

import urllib.parse
import urllib.robotparser
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from html.parser import HTMLParser

from ..config import Settings
from ..db import utc_now
from ..extraction import ExtractionError, extract_document
from ..textnorm import count_words
from .cache import ResponseCache
from .http import RawResponse, canonical_url, request_page

__all__ = ["FetchedPage", "extract_html", "fetch_page", "xml_to_text"]

_SKIP_TAGS = {
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "canvas",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "button",
    "iframe",
}
_BLOCK_TAGS = {
    "p",
    "div",
    "br",
    "li",
    "tr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "section",
    "article",
    "blockquote",
    "pre",
    "table",
    "ul",
    "ol",
    "td",
    "th",
    "main",
    "figure",
    "figcaption",
}
_MAIN_TAGS = {"article", "main"}

_BLOCKED_MARKERS = (
    "subscribe to continue",
    "subscribe to read",
    "sign in to continue",
    "log in to continue",
    "available to subscribers",
    "purchase this article",
    "access denied",
    "enable javascript to continue",
)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.body: list[str] = []
        self.main: list[str] = []
        self.title_parts: list[str] = []
        self._skip_depth = 0
        self._main_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag in _MAIN_TAGS:
            self._main_depth += 1
        if tag in _BLOCK_TAGS:
            self._newline()

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag in _MAIN_TAGS:
            self._main_depth = max(0, self._main_depth - 1)
        if tag in _BLOCK_TAGS:
            self._newline()

    def handle_data(self, data):
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._skip_depth:
            return
        text = " ".join(data.split())
        if not text:
            return
        self.body.append(text + " ")
        if self._main_depth:
            self.main.append(text + " ")

    def _newline(self) -> None:
        self.body.append("\n")
        if self._main_depth:
            self.main.append("\n")


def _clean(parts: list[str]) -> str:
    raw = "".join(parts)
    lines = [" ".join(line.split()) for line in raw.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_html(data: bytes) -> tuple[str, str]:
    """Return ``(title, text)`` for an HTML document."""
    parser = _TextExtractor()
    try:
        parser.feed(data.decode("utf-8", errors="replace"))
        parser.close()
    except Exception:
        return "", ""
    title = " ".join("".join(parser.title_parts).split())
    body = _clean(parser.body)
    main = _clean(parser.main)
    if count_words(main) >= max(120, int(count_words(body) * 0.5)):
        return title, main
    return title, body


def xml_to_text(data: bytes) -> str:
    """Flatten an XML document (for example a Europe PMC full-text record)."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return ""
    chunks: list[str] = []
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] in {"script", "style"}:
            continue
        if element.text and element.text.strip():
            chunks.append(" ".join(element.text.split()))
    return "\n".join(chunks)


@dataclass
class FetchedPage:
    url: str
    final_url: str
    title: str
    text: str
    content_type: str
    retrieved_at: str


def _page(url: str, cfg: Settings, user_agent: str) -> RawResponse:
    """One page request using this run's timeout and retry policy."""
    return request_page(
        url,
        timeout=cfg.online_timeout_seconds,
        user_agent=user_agent,
        retries=cfg.online_max_retries,
        backoff=cfg.online_retry_backoff_seconds,
    )


def _robots_allows(url: str, cfg: Settings, cache: ResponseCache) -> tuple[bool, str]:
    parts = urllib.parse.urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    key = f"robots:{origin}"
    cached = cache.get(key)
    if cached is None:
        response = _page(f"{origin}/robots.txt", cfg, cfg.online_user_agent)
        cached = {
            "text": response.data[:200_000].decode("utf-8", errors="replace")
            if response.ok and response.status < 400
            else None
        }
        cache.set(key, cached)

    text = cached.get("text")
    if not text:
        return True, ""  # no robots.txt available: retrieval is allowed
    parser = urllib.robotparser.RobotFileParser()
    parser.parse(text.splitlines())
    try:
        allowed = parser.can_fetch(cfg.online_user_agent, url)
    except Exception:
        allowed = True
    return (True, "") if allowed else (False, "robots.txt disallows automated retrieval")


def _sniff_content_type(data: bytes) -> str:
    """Some servers label PDFs and pages as generic binary data."""
    head = data[:2048]
    if b"%PDF-" in data[:1024]:
        return "application/pdf"
    if b"<html" in head.lower() or b"<!doctype html" in head.lower():
        return "text/html"
    return "application/octet-stream"


def _looks_blocked(title: str, text: str) -> bool:
    if count_words(text) > 300:
        return False
    haystack = f"{title}\n{text[:3000]}".lower()
    return any(marker in haystack for marker in _BLOCKED_MARKERS)


def fetch_page(
    url: str, cfg: Settings, cache: ResponseCache
) -> tuple[FetchedPage | None, str]:
    """Fetch and extract one page. Returns ``(page, reason_if_skipped)``."""
    target = canonical_url(url)
    cache_key = f"page:{target}"
    cached = cache.get(cache_key)
    if isinstance(cached, dict) and cached.get("text"):
        return FetchedPage(**cached), ""

    if cfg.online_respect_robots:
        allowed, reason = _robots_allows(target, cfg, cache)
        if not allowed:
            return None, reason

    response = _page(target, cfg, cfg.online_user_agent)
    if not response.ok:
        return None, response.error or f"HTTP {response.status}"

    content_type = (response.content_type or "").lower()
    if content_type in {"", "application/octet-stream", "binary/octet-stream"}:
        content_type = _sniff_content_type(response.data)
    title = ""
    try:
        if content_type in {"text/html", "application/xhtml+xml"}:
            title, text = extract_html(response.data)
        elif content_type == "application/pdf":
            extracted = extract_document(
                "page.pdf",
                response.data,
                max_mb=cfg.max_file_mb,
                max_chars=cfg.max_text_chars,
            )
            text = extracted.text
        elif content_type in {"application/xml", "text/xml"}:
            text = xml_to_text(response.data)
        elif content_type == "text/plain":
            text = response.data.decode("utf-8", errors="replace")
        else:
            return None, f"unsupported content type ({content_type or 'unknown'})"
    except ExtractionError as exc:
        return None, str(exc)
    except Exception:
        return None, "the page content could not be parsed"

    text = (text or "").strip()
    if _looks_blocked(title, text):
        return None, "the page appears to require a subscription or login"
    if count_words(text) < cfg.online_min_page_words:
        return None, "too little extractable text (blocked, paywalled or image-only)"

    page = FetchedPage(
        url=target,
        final_url=response.url or target,
        title=title or "",
        text=text[: cfg.max_text_chars],
        content_type=content_type,
        retrieved_at=utc_now(),
    )
    cache.set(cache_key, asdict(page))
    return page, ""
