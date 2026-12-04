"""Online discovery pipeline.

    passages → focused queries → multiple providers → de-duplicated candidates
    → polite full-text retrieval → normalised Documents

Only retrieved full text reaches the matchers. Candidates that could not be
read (paywall, robots policy, fetch limit, error) are kept as leads with the
reason they were skipped, so the report can disclose its own coverage.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

from ..config import Settings
from ..models import (
    SOURCE_CATEGORY_ORDER,
    DiscoveredSource,
    Document,
    OnlineSearchReport,
    ProviderRunStats,
)
from .cache import ResponseCache
from .categorize import categorize_source
from .fetch import fetch_page
from .http import SearchError, canonical_url, is_http_url
from .providers import SearchHit, SearchProvider, resolve_providers
from .queries import SearchQuery, build_search_queries

__all__ = ["OnlineResult", "run_online_search"]

ProgressCallback = Callable[[float, str], None]


@dataclass
class OnlineResult:
    documents: list[Document]
    report: OnlineSearchReport


def _notify(progress: ProgressCallback | None, fraction: float, message: str) -> None:
    if progress is None:
        return
    try:
        progress(max(0.0, min(1.0, fraction)), message)
    except Exception:  # a UI problem must not abort the search
        pass


def _document_id(url: str) -> str:
    digest = hashlib.sha1(canonical_url(url).encode("utf-8")).hexdigest()[:12]
    return f"online-{digest}"


def _rank(hit: SearchHit) -> tuple[int, int, int]:
    return (
        SOURCE_CATEGORY_ORDER.get(hit.category, SOURCE_CATEGORY_ORDER["general"]),
        0 if (hit.fulltext_url or hit.open_access) else 1,
        -len(hit.snippet),
    )


def _search_one(
    provider: SearchProvider,
    query: str,
    cfg: Settings,
    cache: ResponseCache,
) -> list[SearchHit]:
    key = f"search:{provider.name}:{query}:{cfg.online_results_per_provider}"
    cached = cache.get(key)
    if isinstance(cached, list):
        return [SearchHit(**item) for item in cached if isinstance(item, dict)]
    hits = provider.search(query, cfg)
    cache.set(key, [asdict(hit) for hit in hits])
    return hits


def _deduplicate(hits: Sequence[SearchHit]) -> list[SearchHit]:
    unique: list[SearchHit] = []
    seen_urls: set[str] = set()
    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    for hit in hits:
        if not is_http_url(hit.url):
            continue
        url_key = canonical_url(hit.url)
        doi_key = hit.doi.strip().lower()
        title_key = " ".join(hit.title.lower().split())
        if url_key in seen_urls or (doi_key and doi_key in seen_dois):
            continue
        if title_key and title_key in seen_titles:
            continue
        seen_urls.add(url_key)
        seen_titles.add(title_key)
        if doi_key:
            seen_dois.add(doi_key)
        unique.append(hit)
    return unique


def run_online_search(
    submission: Document,
    cfg: Settings,
    *,
    progress: ProgressCallback | None = None,
    cache: ResponseCache | None = None,
) -> OnlineResult:
    """Discover, retrieve and normalise online sources for a submission."""
    report = OnlineSearchReport()

    if not cfg.online_enabled:
        report.status = "Online search is disabled for this check."
        return OnlineResult([], report)

    providers, notes = resolve_providers(cfg)
    report.warnings.extend(notes)
    report.providers = [provider.name for provider in providers]
    if not providers:
        report.status = (
            "No online search provider is available. Configure academic "
            "providers or a web search API key in Settings."
        )
        return OnlineResult([], report)

    queries = build_search_queries(submission, cfg)
    if not queries:
        report.status = (
            "The submission has no passage distinctive enough to search online."
        )
        return OnlineResult([], report)

    max_queries = max(1, cfg.online_max_queries)
    primary = queries[:max_queries]
    expansion = (
        queries[max_queries : max_queries + max(0, cfg.online_max_expansion)]
        if cfg.online_expand_queries
        else []
    )

    cache = cache or ResponseCache.for_settings(cfg)
    hits: list[SearchHit] = []
    executed: list[str] = []
    stats = {
        provider.name: ProviderRunStats(provider.name, provider.label)
        for provider in providers
    }
    total_steps = len(primary) * len(providers)
    step = 0

    def _collect(query: SearchQuery) -> None:
        nonlocal step
        executed.append(query.text)
        for provider in providers:
            step += 1
            _notify(
                progress,
                0.05 + 0.45 * (step / max(1, total_steps)),
                f"Searching {provider.label} for a distinctive phrase ...",
            )
            record = stats[provider.name]
            record.queries += 1
            try:
                found = _search_one(provider, query.text, cfg, cache)
            except SearchError as exc:
                record.failures += 1
                record.error = str(exc)
                found = []
            record.results += len(found)
            hits.extend(found)
            if cfg.online_delay_seconds > 0:
                time.sleep(cfg.online_delay_seconds)

    for query in primary:
        _collect(query)

    # One extra round only when the first round actually found something.
    if expansion and _deduplicate(hits):
        for query in expansion:
            _collect(query)

    unique = _deduplicate(hits)
    ranked = sorted(unique, key=_rank)
    report.discovered_count = len(ranked)

    fetch_limit = max(0, cfg.online_max_fetch)
    documents: list[Document] = []
    skipped: list[DiscoveredSource] = []
    notes_by_reason: Counter[str] = Counter()

    def _lead(hit: SearchHit, category: str, note: str) -> DiscoveredSource:
        """An unread candidate, listed as a lead with the reason it was skipped."""
        return DiscoveredSource(
            title=hit.title,
            url=hit.url,
            provider=hit.provider,
            note=note,
            category=category,
        )

    for position, hit in enumerate(ranked):
        category = categorize_source(
            hit.url,
            provider_category=hit.category,
            venue=hit.venue,
            title=hit.title,
        )
        if position >= fetch_limit:
            skipped.append(
                _lead(
                    hit,
                    category,
                    "Not read: the per-check retrieval limit was reached. "
                    "Listed as a lead only.",
                )
            )
            continue

        _notify(
            progress,
            0.5 + 0.45 * (min(position + 1, fetch_limit) / max(1, fetch_limit)),
            f"Retrieving {position + 1} of {min(len(ranked), fetch_limit)} "
            "candidate source(s) ...",
        )
        page, reason = fetch_page(hit.fulltext_url or hit.url, cfg, cache)
        if page is None:
            notes_by_reason[reason] += 1
            skipped.append(
                _lead(
                    hit,
                    category,
                    f"Not read: {reason}. The search snippet is a lead only "
                    "and was not used as match evidence.",
                )
            )
            continue

        publication = hit.year.strip()
        documents.append(
            Document.from_text(
                _document_id(page.final_url or hit.url),
                page.title.strip() or hit.title,
                page.text,
                author="; ".join(author for author in hit.authors if author),
                year=publication,
                url=page.final_url or hit.url,
                provider=hit.provider,
                category=category,
                publication_date=publication,
                retrieved_at=page.retrieved_at,
            )
        )

    report.discovered = skipped
    report.fetched_count = len(documents)
    report.queries = executed
    report.provider_stats = list(stats.values())
    compared_words = sum(document.word_count for document in documents)
    status = (
        f"Searched {len(providers)} provider(s) with {len(executed)} focused "
        f"quer{'y' if len(executed) == 1 else 'ies'}: {len(ranked)} unique "
        f"candidate source(s), {len(documents)} full-text page(s) retrieved "
        f"({compared_words:,} words compared)."
    )
    failed = [record for record in stats.values() if record.failures]
    if failed:
        status += " Provider issues: " + "; ".join(
            f"{record.label}: {record.error} ({record.failures} failed request(s))"
            for record in failed
        )
        report.warnings.extend(
            f"{record.label} did not answer {record.failures} request(s): "
            f"{record.error}"
            for record in failed
        )
    if skipped:
        status += f" {len(skipped)} candidate(s) could not be read."
        breakdown = (
            " ("
            + ", ".join(
                f"{count}× {reason}" for reason, count in sorted(notes_by_reason.items())
            )
            + ")"
            if notes_by_reason
            else ""
        )
        report.warnings.append(
            f"{len(skipped)} discovered source(s) were not read{breakdown}."
        )
    if not documents:
        report.warnings.append(
            "No accessible full text could be retrieved, so the online coverage "
            "of this check is zero. This is not evidence of originality."
        )
    report.status = status
    _notify(progress, 1.0, "Online source discovery complete.")
    return OnlineResult(documents, report)
