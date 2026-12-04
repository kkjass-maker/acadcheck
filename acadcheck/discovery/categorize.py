"""Source credibility classification from URLs, venues and provider hints.

The categories are deliberately conservative: a domain only counts as
peer-reviewed when it is a known publisher or an academic API said so. Anything
unrecognised is reported as a general web source.
"""

from __future__ import annotations

import urllib.parse

from ..models import (
    SOURCE_EDUCATION,
    SOURCE_GENERAL,
    SOURCE_GOVERNMENT,
    SOURCE_PEER_REVIEWED,
    SOURCE_REPOSITORY,
    SOURCE_UNIVERSITY,
)

__all__ = ["categorize_source"]

_PEER_REVIEWED_DOMAINS = (
    "nature.com",
    "science.org",
    "sciencedirect.com",
    "springer.com",
    "link.springer.com",
    "wiley.com",
    "onlinelibrary.wiley.com",
    "tandfonline.com",
    "sagepub.com",
    "journals.sagepub.com",
    "cambridge.org",
    "academic.oup.com",
    "bmj.com",
    "nejm.org",
    "jamanetwork.com",
    "thelancet.com",
    "plos.org",
    "journals.plos.org",
    "mdpi.com",
    "frontiersin.org",
    "ieeexplore.ieee.org",
    "dl.acm.org",
    "jstor.org",
    "pubmed.ncbi.nlm.nih.gov",
    "doi.org",
    "aps.org",
    "iop.org",
    "royalsocietypublishing.org",
    "biomedcentral.com",
    "springeropen.com",
)

_REPOSITORY_DOMAINS = (
    "arxiv.org",
    "export.arxiv.org",
    "biorxiv.org",
    "medrxiv.org",
    "ssrn.com",
    "europepmc.org",
    "ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "researchgate.net",
    "academia.edu",
    "osf.io",
    "zenodo.org",
    "figshare.com",
    "hal.science",
    "semanticscholar.org",
    "core.ac.uk",
    "base-search.net",
)

_EDUCATION_DOMAINS = (
    "wikipedia.org",
    "en.wikipedia.org",
    "wikibooks.org",
    "khanacademy.org",
    "openstax.org",
    "coursera.org",
    "edx.org",
    "mitopencourseware.net",
    "oercommons.org",
    "ted.com",
)

_GOVERNMENT_SUFFIXES = (".gov", ".gov.uk", ".gov.au", ".gc.ca", ".europa.eu", ".gov.in")
_UNIVERSITY_SUFFIXES = (".edu", ".ac.uk", ".edu.au", ".ac.nz", ".ac.jp", ".edu.cn")
_UNIVERSITY_MARKERS = ("university", "universiteit", "universidade", "universitat")


def _host(url: str) -> str:
    try:
        host = urllib.parse.urlsplit(url).netloc.lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def _domain_matches(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == domain or host.endswith("." + domain) for domain in domains)


def categorize_source(
    url: str,
    *,
    provider_category: str = "",
    venue: str = "",
    title: str = "",
) -> str:
    """Classify a source into one of the credibility categories."""
    if provider_category in {
        SOURCE_PEER_REVIEWED,
        SOURCE_REPOSITORY,
        SOURCE_UNIVERSITY,
        SOURCE_GOVERNMENT,
        SOURCE_EDUCATION,
    }:
        return provider_category

    host = _host(url)
    if not host:
        return SOURCE_GENERAL
    if _domain_matches(host, _REPOSITORY_DOMAINS):
        return SOURCE_REPOSITORY
    if _domain_matches(host, _PEER_REVIEWED_DOMAINS):
        return SOURCE_PEER_REVIEWED
    if host.endswith(_GOVERNMENT_SUFFIXES):
        return SOURCE_GOVERNMENT
    if host.endswith(_UNIVERSITY_SUFFIXES):
        return SOURCE_UNIVERSITY
    if _domain_matches(host, _EDUCATION_DOMAINS):
        return SOURCE_EDUCATION

    haystack = f"{venue} {title}".lower()
    if any(marker in haystack for marker in _UNIVERSITY_MARKERS):
        return SOURCE_UNIVERSITY
    return SOURCE_GENERAL
