"""Search providers.

Two families share one interface:

* **Academic APIs** (Semantic Scholar, Crossref, OpenAlex, arXiv, Europe PMC)
  return metadata and, where the record is open access, a full-text URL.
  They need no API key.
* **Web search APIs** (Brave, Serper, Tavily or a generic JSON endpoint) return
  ordinary web results. One of them may be configured with an API key.

A provider must never invent a URL: every hit comes from the provider's own
response. Adding a provider means registering one function here; the detection
engine and the report are unaware of provider specifics.
"""

from __future__ import annotations

import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from ..config import Settings
from ..models import (
    SOURCE_GENERAL,
    SOURCE_PEER_REVIEWED,
    SOURCE_REPOSITORY,
)
from .http import SearchError, is_http_url, request_json, request_page

__all__ = ["PROVIDERS", "SearchHit", "SearchProvider", "resolve_providers"]

_ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


@dataclass(frozen=True)
class SearchHit:
    """One result returned by a provider. A snippet is a lead, never evidence."""

    title: str
    url: str
    snippet: str = ""
    provider: str = ""
    year: str = ""
    venue: str = ""
    authors: tuple[str, ...] = ()
    doi: str = ""
    category: str = SOURCE_GENERAL
    fulltext_url: str = ""
    open_access: bool = False


@dataclass(frozen=True)
class SearchProvider:
    name: str
    label: str
    category: str
    search: Callable[[str, Settings], list[SearchHit]]
    requires_key: bool = False
    key_setting: str = "search_api_key"


def _strip_tags(value: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", value or "").split())


def _json(url: str, cfg: Settings, **kwargs: Any) -> dict[str, Any]:
    """One JSON API request using this run's timeout and retry policy."""
    return request_json(
        url,
        timeout=cfg.online_timeout_seconds,
        retries=cfg.online_max_retries,
        backoff=cfg.online_retry_backoff_seconds,
        **kwargs,
    )


def _web_hits(items: Iterable[object], provider: str) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or item.get("link") or "").strip()
        if not is_http_url(url):
            continue
        hits.append(
            SearchHit(
                title=str(item.get("title") or "").strip() or url,
                url=url,
                snippet=str(
                    item.get("snippet")
                    or item.get("description")
                    or item.get("content")
                    or ""
                ).strip(),
                provider=provider,
                category=SOURCE_GENERAL,
            )
        )
    return hits


# ----------------------------------------------------------------------
# Web search APIs
# ----------------------------------------------------------------------
def _search_brave(query: str, cfg: Settings) -> list[SearchHit]:
    url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(
        {
            "q": query,
            "count": max(1, cfg.online_results_per_provider),
            "safesearch": "off",
        }
    )
    payload = _json(
        url,
        cfg,
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": cfg.search_api_key or "",
        },
    )
    return _web_hits((payload.get("web") or {}).get("results") or [], "brave")


def _search_serper(query: str, cfg: Settings) -> list[SearchHit]:
    payload = _json(
        "https://google.serper.dev/search",
        cfg,
        headers={"X-API-KEY": cfg.search_api_key or ""},
        body={"q": query, "num": max(1, cfg.online_results_per_provider)},
    )
    return _web_hits(payload.get("organic") or [], "serper")


def _search_tavily(query: str, cfg: Settings) -> list[SearchHit]:
    payload = _json(
        "https://api.tavily.com/search",
        cfg,
        body={
            "api_key": cfg.search_api_key or "",
            "query": query,
            "max_results": max(1, cfg.online_results_per_provider),
            "search_depth": "basic",
            "include_answer": False,
        },
    )
    return _web_hits(payload.get("results") or [], "tavily")


def _search_generic(query: str, cfg: Settings) -> list[SearchHit]:
    endpoint = (cfg.search_endpoint or "").strip()
    if not is_http_url(endpoint):
        raise SearchError(
            "ACADCHECK_SEARCH_ENDPOINT must be an http(s) URL for the generic provider"
        )
    payload = _json(
        endpoint,
        cfg,
        body={
            "query": query,
            "api_key": cfg.search_api_key or "",
            "max_results": max(1, cfg.online_results_per_provider),
        },
    )
    items = payload.get("results") or payload.get("items") or []
    return _web_hits(items, "generic")


# ----------------------------------------------------------------------
# Academic APIs
# ----------------------------------------------------------------------
def _search_semantic_scholar(query: str, cfg: Settings) -> list[SearchHit]:
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(
        {
            "query": query,
            "limit": max(1, cfg.online_results_per_provider),
            "fields": "title,abstract,year,venue,authors,externalIds,url,openAccessPdf",
        }
    )
    headers = {}
    if cfg.semantic_scholar_api_key:
        headers["x-api-key"] = cfg.semantic_scholar_api_key
    payload = _json(url, cfg, headers=headers)

    hits: list[SearchHit] = []
    for item in payload.get("data") or []:
        if not isinstance(item, dict):
            continue
        doi = str((item.get("externalIds") or {}).get("DOI") or "")
        paper_url = str(item.get("url") or "").strip()
        if not is_http_url(paper_url) and doi:
            paper_url = f"https://doi.org/{doi}"
        if not is_http_url(paper_url):
            continue
        pdf = item.get("openAccessPdf") or {}
        pdf_url = str(pdf.get("url") or "")
        authors = tuple(
            str((author or {}).get("name") or "").strip()
            for author in item.get("authors") or []
            if (author or {}).get("name")
        )
        hits.append(
            SearchHit(
                title=str(item.get("title") or "").strip() or paper_url,
                url=paper_url,
                snippet=str(item.get("abstract") or "").strip(),
                provider="semantic_scholar",
                year=str(item.get("year") or ""),
                venue=str(item.get("venue") or ""),
                authors=authors,
                doi=doi,
                category=SOURCE_PEER_REVIEWED,
                fulltext_url=pdf_url if is_http_url(pdf_url) else "",
                open_access=bool(pdf_url),
            )
        )
    return hits


def _crossref_date(item: dict) -> str:
    parts = ((item.get("issued") or {}).get("date-parts") or [[None]])[0]
    return "-".join(str(part) for part in parts if part) if parts else ""


def _search_crossref(query: str, cfg: Settings) -> list[SearchHit]:
    params = {
        "query.bibliographic": query,
        "rows": max(1, cfg.online_results_per_provider),
        "select": "DOI,title,abstract,issued,container-title,author,URL",
    }
    if cfg.online_contact_email:
        params["mailto"] = cfg.online_contact_email
    payload = _json(
        "https://api.crossref.org/works?" + urllib.parse.urlencode(params), cfg
    )

    hits: list[SearchHit] = []
    for item in (payload.get("message") or {}).get("items") or []:
        if not isinstance(item, dict):
            continue
        doi = str(item.get("DOI") or "")
        url = str(item.get("URL") or "").strip()
        if not is_http_url(url) and doi:
            url = f"https://doi.org/{doi}"
        if not is_http_url(url):
            continue
        titles = item.get("title") or []
        authors = tuple(
            ", ".join(
                part
                for part in (author.get("family"), author.get("given"))
                if part
            )
            for author in item.get("author") or []
        )
        venues = item.get("container-title") or []
        hits.append(
            SearchHit(
                title=str(titles[0] if titles else "").strip() or url,
                url=url,
                snippet=_strip_tags(str(item.get("abstract") or "")),
                provider="crossref",
                year=_crossref_date(item),
                venue=str(venues[0] if venues else ""),
                authors=authors,
                doi=doi,
                category=SOURCE_PEER_REVIEWED,
            )
        )
    return hits


def _openalex_abstract(index: dict | None) -> str:
    if not index:
        return ""
    positions: dict[int, str] = {}
    for word, spots in index.items():
        for spot in spots or []:
            positions[int(spot)] = word
    return " ".join(positions[position] for position in sorted(positions))


def _search_openalex(query: str, cfg: Settings) -> list[SearchHit]:
    params = {
        "search": query,
        "per-page": max(1, cfg.online_results_per_provider),
    }
    if cfg.online_contact_email:
        params["mailto"] = cfg.online_contact_email
    payload = _json(
        "https://api.openalex.org/works?" + urllib.parse.urlencode(params), cfg
    )

    hits: list[SearchHit] = []
    for item in payload.get("results") or []:
        if not isinstance(item, dict):
            continue
        open_access = item.get("open_access") or {}
        oa_url = str(open_access.get("oa_url") or "")
        landing = str((item.get("primary_location") or {}).get("landing_page_url") or "")
        doi = str(item.get("doi") or "")
        url = oa_url or landing
        if not is_http_url(url) and doi:
            url = doi
        if not is_http_url(url):
            continue
        authors = tuple(
            str((authorship.get("author") or {}).get("display_name") or "").strip()
            for authorship in item.get("authorships") or []
            if (authorship.get("author") or {}).get("display_name")
        )
        venue = str(
            ((item.get("primary_location") or {}).get("source") or {}).get(
                "display_name"
            )
            or ""
        )
        hits.append(
            SearchHit(
                title=str(item.get("title") or "").strip() or url,
                url=url,
                snippet=_openalex_abstract(item.get("abstract_inverted_index")),
                provider="openalex",
                year=str(item.get("publication_year") or ""),
                venue=venue,
                authors=authors,
                doi=doi,
                category=SOURCE_PEER_REVIEWED,
                fulltext_url=oa_url if is_http_url(oa_url) else "",
                open_access=bool(open_access.get("is_oa")),
            )
        )
    return hits


def _search_arxiv(query: str, cfg: Settings) -> list[SearchHit]:
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {
            "search_query": f'all:"{query}"',
            "start": 0,
            "max_results": max(1, cfg.online_results_per_provider),
        }
    )
    response = request_page(
        url,
        timeout=cfg.online_timeout_seconds,
        retries=cfg.online_max_retries,
        backoff=cfg.online_retry_backoff_seconds,
    )
    if not response.ok:
        raise SearchError(response.error or f"HTTP {response.status}")
    try:
        root = ET.fromstring(response.data)
    except ET.ParseError as exc:
        raise SearchError("arXiv returned invalid XML") from exc

    hits: list[SearchHit] = []
    for entry in root.findall("atom:entry", _ARXIV_NS):
        identifier = (entry.findtext("atom:id", default="", namespaces=_ARXIV_NS) or "").strip()
        if not is_http_url(identifier):
            continue
        pdf_url = ""
        for link in entry.findall("atom:link", _ARXIV_NS):
            if link.get("title") == "pdf" and is_http_url(link.get("href", "")):
                pdf_url = link.get("href", "")
        authors = tuple(
            (author.findtext("atom:name", default="", namespaces=_ARXIV_NS) or "").strip()
            for author in entry.findall("atom:author", _ARXIV_NS)
        )
        published = (
            entry.findtext("atom:published", default="", namespaces=_ARXIV_NS) or ""
        )[:10]
        hits.append(
            SearchHit(
                title=" ".join(
                    (entry.findtext("atom:title", default="", namespaces=_ARXIV_NS) or "").split()
                )
                or identifier,
                url=identifier.replace("http://", "https://"),
                snippet=" ".join(
                    (entry.findtext("atom:summary", default="", namespaces=_ARXIV_NS) or "").split()
                ),
                provider="arxiv",
                year=published[:4],
                venue="arXiv",
                authors=tuple(author for author in authors if author),
                category=SOURCE_REPOSITORY,
                fulltext_url=pdf_url.replace("http://", "https://"),
                open_access=bool(pdf_url),
            )
        )
    return hits


def _search_europe_pmc(query: str, cfg: Settings) -> list[SearchHit]:
    params = {
        "query": f'"{query}"',
        "format": "json",
        "pageSize": max(1, cfg.online_results_per_provider),
        "resultType": "core",
    }
    payload = _json(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        + urllib.parse.urlencode(params),
        cfg,
    )

    hits: list[SearchHit] = []
    for item in (payload.get("resultList") or {}).get("result") or []:
        if not isinstance(item, dict):
            continue
        pmcid = str(item.get("pmcid") or "")
        source = str(item.get("source") or "MED")
        identifier = str(item.get("id") or "")
        landing = (
            f"https://europepmc.org/article/{source}/{identifier}"
            if identifier
            else ""
        )
        if not is_http_url(landing):
            doi = str(item.get("doi") or "")
            landing = f"https://doi.org/{doi}" if doi else ""
        if not is_http_url(landing):
            continue
        open_access = str(item.get("isOpenAccess") or "").upper() == "Y"
        fulltext_url = (
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
            if pmcid and open_access
            else ""
        )
        hits.append(
            SearchHit(
                title=str(item.get("title") or "").strip().rstrip(".") or landing,
                url=landing,
                snippet=_strip_tags(str(item.get("abstractText") or "")),
                provider="europe_pmc",
                year=str(item.get("pubYear") or ""),
                venue=str(
                    ((item.get("journalInfo") or {}).get("journal") or {}).get("title")
                    or "Europe PMC"
                ),
                doi=str(item.get("doi") or ""),
                category=SOURCE_REPOSITORY,
                fulltext_url=fulltext_url,
                open_access=open_access,
            )
        )
    return hits


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------
ACADEMIC_PROVIDERS: tuple[SearchProvider, ...] = (
    SearchProvider("semantic_scholar", "Semantic Scholar", SOURCE_PEER_REVIEWED, _search_semantic_scholar),
    SearchProvider("crossref", "Crossref", SOURCE_PEER_REVIEWED, _search_crossref),
    SearchProvider("openalex", "OpenAlex", SOURCE_PEER_REVIEWED, _search_openalex),
    SearchProvider("arxiv", "arXiv", SOURCE_REPOSITORY, _search_arxiv),
    SearchProvider("europe_pmc", "Europe PMC", SOURCE_REPOSITORY, _search_europe_pmc),
)

WEB_PROVIDERS: tuple[SearchProvider, ...] = (
    SearchProvider("brave", "Brave Search", SOURCE_GENERAL, _search_brave, requires_key=True),
    SearchProvider("serper", "Google via Serper", SOURCE_GENERAL, _search_serper, requires_key=True),
    SearchProvider("tavily", "Tavily", SOURCE_GENERAL, _search_tavily, requires_key=True),
    SearchProvider(
        "generic",
        "Generic search API",
        SOURCE_GENERAL,
        _search_generic,
        requires_key=True,
        key_setting="search_api_key",
    ),
)

PROVIDERS: dict[str, SearchProvider] = {
    provider.name: provider for provider in ACADEMIC_PROVIDERS + WEB_PROVIDERS
}


def _key_present(cfg: Settings, provider: SearchProvider) -> bool:
    return bool(getattr(cfg, provider.key_setting, ""))


def resolve_providers(cfg: Settings) -> tuple[list[SearchProvider], list[str]]:
    """Select the providers for one run and explain anything that was skipped."""
    if not cfg.online_enabled:
        return [], ["Online search is disabled (ACADCHECK_ONLINE=off)."]

    notes: list[str] = []
    requested = [
        name.strip().lower()
        for name in (cfg.online_providers or "").split(",")
        if name.strip()
    ]

    if requested:
        providers: list[SearchProvider] = []
        for name in dict.fromkeys(requested):
            provider = PROVIDERS.get(name)
            if provider is None:
                notes.append(f"Unknown search provider '{name}' was ignored.")
                continue
            if provider.requires_key and not _key_present(cfg, provider):
                notes.append(
                    f"{provider.label} skipped: ACADCHECK_SEARCH_API_KEY is not set."
                )
                continue
            providers.append(provider)
        return providers, notes

    providers = list(ACADEMIC_PROVIDERS)
    web_name = (cfg.search_provider or "none").strip().lower()
    web = PROVIDERS.get(web_name)
    if web_name in {"", "none"}:
        pass
    elif web is None:
        notes.append(
            f"Unknown web search provider '{web_name}'; only open academic APIs "
            "were queried."
        )
    elif web.requires_key and not _key_present(cfg, web):
        notes.append(
            f"{web.label} skipped: ACADCHECK_SEARCH_API_KEY is not set, so only "
            "open academic APIs were queried."
        )
    else:
        providers.insert(0, web)
    return providers, notes
