"""Search provider tests (no network access: API responses are stubbed)."""

from __future__ import annotations

from acadcheck.config import Settings
from acadcheck.discovery import providers
from acadcheck.discovery.http import RawResponse


def test_academic_providers_need_no_key():
    selected, notes = providers.resolve_providers(Settings())

    names = {provider.name for provider in selected}
    assert {
        "semantic_scholar",
        "crossref",
        "openalex",
        "arxiv",
        "europe_pmc",
    } <= names
    assert not {"brave", "serper", "tavily"} & names
    assert notes == []

    # A configured web provider without a key is skipped with an explanation.
    configured, notes = providers.resolve_providers(Settings(search_provider="serper"))
    assert "serper" not in {provider.name for provider in configured}
    assert any("ACADCHECK_SEARCH_API_KEY" in note for note in notes)


def test_configured_web_provider_is_added_when_key_exists():
    settings = Settings(search_provider="serper", search_api_key="key")
    selected, _ = providers.resolve_providers(settings)

    assert selected[0].name == "serper"


def test_explicit_provider_list_and_unknown_names():
    settings = Settings(online_providers="openalex, not_a_provider, brave")
    selected, notes = providers.resolve_providers(settings)

    assert [provider.name for provider in selected] == ["openalex"]
    assert any("not_a_provider" in note for note in notes)
    assert any("Brave" in note for note in notes)


def test_disabled_online_search_returns_no_providers():
    selected, notes = providers.resolve_providers(Settings(online_enabled=False))
    assert selected == []
    assert notes


def test_crossref_parses_metadata(monkeypatch):
    payload = {
        "message": {
            "items": [
                {
                    "DOI": "10.1234/abc",
                    "title": ["A Crossref study"],
                    "abstract": "<jats:p>Structured abstract text.</jats:p>",
                    "issued": {"date-parts": [[2020, 5]]},
                    "container-title": ["Journal of Tests"],
                    "author": [{"family": "Doe", "given": "Jane"}],
                    "URL": "https://doi.org/10.1234/abc",
                }
            ]
        }
    }
    monkeypatch.setattr(providers, "request_json", lambda *args, **kwargs: payload)

    hits = providers._search_crossref("wetland restoration", Settings())

    assert len(hits) == 1
    hit = hits[0]
    assert hit.category == "peer_reviewed"
    assert hit.doi == "10.1234/abc"
    assert hit.year == "2020-5"
    assert hit.venue == "Journal of Tests"
    assert hit.authors == ("Doe, Jane",)
    assert hit.snippet == "Structured abstract text."


def test_openalex_rebuilds_abstract_and_prefers_open_access(monkeypatch):
    payload = {
        "results": [
            {
                "title": "An OpenAlex work",
                "doi": "https://doi.org/10.5555/x",
                "publication_year": 2021,
                "open_access": {
                    "oa_url": "https://repository.example/paper.pdf",
                    "is_oa": True,
                },
                "primary_location": {
                    "landing_page_url": "https://journal.example/work",
                    "source": {"display_name": "Journal of Examples"},
                },
                "authorships": [{"author": {"display_name": "A. Author"}}],
                "abstract_inverted_index": {"restored": [0], "wetlands": [1], "work": [2]},
            }
        ]
    }
    monkeypatch.setattr(providers, "request_json", lambda *args, **kwargs: payload)

    hits = providers._search_openalex("wetlands", Settings())

    hit = hits[0]
    assert hit.snippet == "restored wetlands work"
    assert hit.url == "https://repository.example/paper.pdf"
    assert hit.fulltext_url == "https://repository.example/paper.pdf"
    assert hit.open_access is True
    assert hit.venue == "Journal of Examples"


def test_semantic_scholar_falls_back_to_doi_url(monkeypatch):
    payload = {
        "data": [
            {
                "title": "A Semantic Scholar paper",
                "year": 2020,
                "venue": "Venue",
                "authors": [{"name": "Jane Doe"}],
                "externalIds": {"DOI": "10.9999/ss"},
                "url": "",
                "openAccessPdf": {},
            }
        ]
    }
    monkeypatch.setattr(providers, "request_json", lambda *args, **kwargs: payload)

    hits = providers._search_semantic_scholar("paraphrase", Settings())

    assert hits[0].url == "https://doi.org/10.9999/ss"
    assert hits[0].fulltext_url == ""
    assert hits[0].category == "peer_reviewed"


def test_arxiv_parses_atom_feed(monkeypatch):
    xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/1234.5678v1</id>
        <title>Attention  Efficiency in Small Models</title>
        <summary>An abstract about efficient attention.</summary>
        <published>2023-04-01T00:00:00Z</published>
        <author><name>Jane Doe</name></author>
        <link title="pdf" href="http://arxiv.org/pdf/1234.5678v1"/>
      </entry>
    </feed>"""
    response = RawResponse(
        ok=True,
        status=200,
        url="https://export.arxiv.org/api/query",
        content_type="application/atom+xml",
        data=xml,
    )
    monkeypatch.setattr(providers, "request_page", lambda *args, **kwargs: response)

    hits = providers._search_arxiv("efficient attention", Settings())

    assert hits[0].url == "https://arxiv.org/abs/1234.5678v1"
    assert hits[0].fulltext_url == "https://arxiv.org/pdf/1234.5678v1"
    assert hits[0].category == "repository"
    assert hits[0].title == "Attention Efficiency in Small Models"
    assert hits[0].year == "2023"


def test_europe_pmc_uses_open_access_full_text(monkeypatch):
    payload = {
        "resultList": {
            "result": [
                {
                    "id": "PMC123456",
                    "source": "PMC",
                    "pmcid": "PMC123456",
                    "title": "A Europe PMC paper.",
                    "abstractText": "Abstract text.",
                    "pubYear": "2022",
                    "isOpenAccess": "Y",
                    "doi": "10.1111/pmc",
                    "journalInfo": {"journal": {"title": "Journal of PMC"}},
                }
            ]
        }
    }
    monkeypatch.setattr(providers, "request_json", lambda *args, **kwargs: payload)

    hits = providers._search_europe_pmc("microplastics", Settings())

    hit = hits[0]
    assert hit.url == "https://europepmc.org/article/PMC/PMC123456"
    assert hit.fulltext_url == (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC123456/fullTextXML"
    )
    assert hit.category == "repository"
    assert hit.year == "2022"
