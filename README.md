# AcadCheck

AcadCheck is an academic similarity checker built around **online multi-source
discovery**. Students and researchers upload a PDF, DOCX or TXT file (or paste
text); AcadCheck searches academic APIs and, if configured, a web search API,
retrieves the accessible full text of what it finds, and compares that text with
the submission.

Every displayed number comes from a comparison against **retrieved source
text**. Search-result snippets are never used as evidence. When nothing can be
retrieved, the report says so instead of guessing.

> **Similarity is evidence, not a verdict.** A high score does not prove
> plagiarism, and a low score does not prove originality. AcadCheck is not a
> substitute for a licensed database such as Turnitin.

## What it does

- Upload PDF, DOCX or TXT, or paste text directly.
- Split the submission into passages and generate focused, distinctive search
  queries rather than sending the whole document as one query.
- Search **five academic APIs** with no key required — Semantic Scholar,
  Crossref, OpenAlex, arXiv and Europe PMC — plus an optional web search API
  (Brave, Serper, Tavily or a generic JSON endpoint).
- De-duplicate results across providers and prioritise academically credible
  sources.
- Retrieve accessible full text (HTML articles, PDFs, Europe PMC XML), respecting
  `robots.txt`; skip paywalled, blocked, unsupported or too-short pages with a
  stated reason.
- Run three independent detectors over the retrieved text: exact phrase
  matching, TF-IDF lexical similarity and optional sentence-embedding semantic
  similarity.
- Report the overall matched percentage **and** each detector's share, plus
  source title, URL, publication year, retrieval timestamp and credibility
  category for every matched passage.
- Cache search responses and pages (SQLite, TTL) to avoid repeat API calls.
- Export a PDF report and JSON data.
- Keep the local document library as an **optional supplementary** comparison.

## Requirements

- Python 3.11 or newer (developed on 3.12)
- Internet access for online discovery
- Optional: `sentence-transformers` for semantic detection (downloads a small
  model on first use)
- Optional: an API key for Brave, Serper, Tavily or a generic search endpoint

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# optional semantic detection
pip install -r requirements-semantic.txt
```

Or with `uv`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run

```bash
.venv/bin/streamlit run app.py
```

Streamlit prints the local URL (usually <http://localhost:8501>). Online search
works out of the box through the academic APIs; no key is required for a first
run.

The sample library is optional:

```bash
.venv/bin/python -m scripts.seed_samples
```

## Project layout

```
app.py                          Streamlit entry point
acadcheck/
  config.py                     settings, environment overrides, editable fields
  textnorm.py                   normalization, original-offset map, sentences
  extraction.py                 PDF/DOCX/TXT extraction and validation
  models.py                     documents, passages, categories, report models
  db.py                         SQLite schema, connections, response cache table
  repository.py                 local sources, analyses, settings persistence
  samples.py                    sample corpus metadata
  engine/
    __init__.py                 comparison orchestration (source-agnostic)
    exact.py                    exact phrase matcher
    tfidf.py                    TF-IDF sentence and document matcher
    semantic.py                 optional sentence-embedding matcher
    passages.py                 shared sentence-grouping rule
    aggregate.py                overlap resolution, evidence, per-detector shares
    types.py                    engine dataclasses
  discovery/
    providers.py                provider registry: academic APIs + web search APIs
    queries.py                  passage-level query generation
    pipeline.py                 search → de-duplicate → retrieve → Documents
    fetch.py                    robots.txt, page retrieval, HTML/PDF/XML extraction
    categorize.py               source credibility classification
    cache.py                    TTL response cache
    http.py                     JSON/page HTTP helpers, URL canonicalisation
  reporting/pdf_report.py       PDF export
  ui/theme.py                   visual theme
  ui/pages.py                   dashboard, check, local library, report, settings
data/samples/                   original sample sources and submissions
data/acadcheck.db               local SQLite database (created on first run)
scripts/seed_samples.py         seeds the sample library, writes PDF/DOCX demos
tests/                          pytest suite
```

## How a check works

1. **Extraction and normalization.** PDF text via PyMuPDF, DOCX via python-docx,
   TXT with UTF-8 / Windows-1252 / Latin-1 decoding. Image-only PDFs are rejected
   because OCR is out of scope. Every normalized character keeps a pointer back
   to the original document, so quotes are exact.
2. **Query generation.** The submission is grouped into sentence chunks; the most
   distinctive sentence in each chunk supplies a short phrase. Queries are
   de-duplicated and limited by `ACADCHECK_ONLINE_MAX_QUERIES`. Distinctive
   phrases are searched, never the whole document at once.
3. **Multi-provider search.** Each query is sent to the selected providers.
   Results are combined, de-duplicated by canonical URL, DOI and title, and
   ranked with peer-reviewed sources first.
4. **Retrieval.** Up to `ACADCHECK_ONLINE_MAX_FETCH` candidates are fetched.
   `robots.txt` is consulted first; 401/402/403/451 pages, paywall markers,
   unsupported content types and pages with too little text are skipped and
   listed with the reason. Only what a page actually serves is extracted.
5. **Detection.** Exact phrases (word n-grams, verified token by token), TF-IDF
   sentence cosine, and optional sentence embeddings all run against retrieved
   documents.
6. **Aggregation.** Matches are resolved strongest-first (exact > TF-IDF >
   semantic). Overlapping word ranges are trimmed, so a passage is counted once;
   the overall percentage is the union of covered word characters, and each
   detector's own share is reported separately.

## Search providers

Academic APIs need no key:

| Provider | What it returns | Category |
| --- | --- | --- |
| Semantic Scholar | paper metadata, optional open-access PDF | peer-reviewed |
| Crossref | DOI metadata and abstracts | peer-reviewed |
| OpenAlex | works, abstracts, open-access locations | peer-reviewed |
| arXiv | preprints with PDF links | research repository |
| Europe PMC | life-science records with open-access full text | research repository |

Optional web search APIs (Google-indexed content through an approved provider):

| Provider | Setting |
| --- | --- |
| Brave Search | `ACADCHECK_SEARCH_PROVIDER=brave` |
| Google via Serper | `ACADCHECK_SEARCH_PROVIDER=serper` |
| Tavily | `ACADCHECK_SEARCH_PROVIDER=tavily` |
| Generic JSON endpoint | `ACADCHECK_SEARCH_PROVIDER=generic` + `ACADCHECK_SEARCH_ENDPOINT` |

```bash
export ACADCHECK_SEARCH_PROVIDER=brave
export ACADCHECK_SEARCH_API_KEY=...     # keep secrets out of source control
```

A `generic` provider expects a POST with `{"query", "api_key", "max_results"}`
and `{"results": [{"title", "url", "snippet"}, ...]}`.

Adding a provider means registering one function in
`acadcheck/discovery/providers.py`; the detection engine and the report do not
change.

## Retrieval and access policy

- Only documented APIs and publicly accessible pages are requested.
- `robots.txt` is fetched and honoured; disallowed pages are not requested.
- Paywalls, logins and access restrictions are never bypassed. Blocked pages are
  skipped and disclosed.
- No URL is invented, guessed or rewritten; every link comes from a provider
  response or an HTTP redirect.
- Search-result snippets are used only to describe a lead. They never contribute
  to a similarity percentage.
- Every skipped candidate is listed with its reason, so the report discloses its
  own coverage.
- Rate limits (HTTP 429), timeouts and transient server errors are retried a
  bounded number of times with exponential backoff (honouring `Retry-After`).
  The report shows each provider's query count, results and failed requests.
- Search and page responses are cached in SQLite with a configurable TTL.

## Source categories

Every source is classified as peer-reviewed publication, research repository,
university/institutional site, government site, educational publication or
general web/blog. The report groups sources by category, and the classification
is derived from the provider's metadata and the source domain — it is not a
guarantee of quality.

## Configuration

**Settings page** (stored in SQLite, no restart): matching thresholds, focused
queries per check, results per provider, full texts retrieved per check, minimum
page length, provider list, query expansion, cache lifetime.

**Environment variables** (read at start; a project-root `.env` file is loaded if
present):

| Variable | Default | Purpose |
| --- | --- | --- |
| `ACADCHECK_DB_PATH` | `data/acadcheck.db` | SQLite location (also caches responses) |
| `ACADCHECK_MAX_FILE_MB` | `25` | upload size limit |
| `ACADCHECK_MAX_TEXT_CHARS` | `400000` | text truncation limit |
| `ACADCHECK_MIN_DOCUMENT_WORDS` | `50` | shortest analysable submission |
| `ACADCHECK_MIN_PASSAGE_WORDS` | `8` | shortest reported passage |
| `ACADCHECK_MAX_PASSAGES` | `200` | report cap |
| `ACADCHECK_EXACT_NGRAM_WORDS` | `6` | fingerprint size |
| `ACADCHECK_MIN_EXACT_PHRASE_WORDS` | `6` | shortest exact phrase |
| `ACADCHECK_EXACT_MAX_POSTINGS` | `40` | boilerplate cut-off |
| `ACADCHECK_TFIDF_MIN_SENTENCE_WORDS` | `8` | sentence filter |
| `ACADCHECK_TFIDF_PASSAGE_THRESHOLD` | `0.45` | TF-IDF cut-off |
| `ACADCHECK_TFIDF_MAX_SOURCE_SENTENCES` | `6000` | performance cap |
| `ACADCHECK_SEMANTIC` | `on` | enable embeddings |
| `ACADCHECK_SEMANTIC_THRESHOLD` | `0.60` | semantic cut-off |
| `ACADCHECK_SEMANTIC_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | model name |
| `ACADCHECK_ONLINE` | `on` | enable online search |
| `ACADCHECK_ONLINE_PROVIDERS` | empty (auto) | comma-separated provider subset |
| `ACADCHECK_ONLINE_MAX_QUERIES` | `6` | focused queries per check |
| `ACADCHECK_ONLINE_RESULTS_PER_PROVIDER` | `5` | results kept per provider |
| `ACADCHECK_ONLINE_MAX_FETCH` | `10` | full texts retrieved per check |
| `ACADCHECK_ONLINE_MAX_EXPANSION` | `2` | extra queries when sources are found |
| `ACADCHECK_ONLINE_QUERY_PHRASE_WORDS` | `12` | words per query phrase |
| `ACADCHECK_ONLINE_QUERY_GROUP_WORDS` | `40` | passage size used for queries |
| `ACADCHECK_ONLINE_DELAY` | `0.5` | delay between provider calls |
| `ACADCHECK_ONLINE_TIMEOUT` | `12` | network timeout in seconds |
| `ACADCHECK_ONLINE_MAX_RETRIES` | `2` | extra attempts after a rate limit or timeout |
| `ACADCHECK_ONLINE_RETRY_BACKOFF_SECONDS` | `1.5` | base exponential backoff between attempts |
| `ACADCHECK_ONLINE_RESPECT_ROBOTS` | `on` | honour robots.txt |
| `ACADCHECK_ONLINE_MIN_PAGE_WORDS` | `40` | minimum words for a retrieved page |
| `ACADCHECK_ONLINE_CONTACT_EMAIL` | unset | polite contact for Crossref/OpenAlex |
| `ACADCHECK_SEARCH_PROVIDER` | `none` | `brave`, `serper`, `tavily`, `generic` |
| `ACADCHECK_SEARCH_API_KEY` | unset | web provider key (environment only) |
| `ACADCHECK_SEARCH_ENDPOINT` | unset | URL for `generic` |
| `ACADCHECK_SEMANTIC_SCHOLAR_API_KEY` | unset | optional, raises S2 rate limits |
| `ACADCHECK_CACHE_ENABLED` | `on` | cache provider and page responses |
| `ACADCHECK_CACHE_TTL_HOURS` | `24` | cache lifetime |

API keys are read only from the environment. They are never written to the
database, to a report, or to a log line.

## Sample data

`data/samples/` contains four original sample papers and two demo submissions.
They are useful for offline testing of the matchers and the UI; online search
does not need them.

- `submission_partial_copy.txt` mixes a verbatim passage and lightly paraphrased
  passages with original writing.
- `submission_original.txt` is independently written on the same topic as the
  attention source. At the default thresholds it has no exact or TF-IDF
  passages, so it checks that differently worded work is not flagged; semantic
  detection reports one sentence as shared meaning.

## Tests

```bash
.venv/bin/python -m pytest
```

The suite covers normalization and offset mapping, extraction (including scanned
PDF refusal), exact matching, TF-IDF matching, semantic matching with a fake
embedding model, overlap aggregation and per-detector percentages, query
generation, source categorisation, provider API parsing, robots/paywall
retrieval rules, retry and backoff behaviour, per-provider report counts, the
response cache, the online pipeline, database round trips,
PDF export and the end-to-end pipeline on the sample documents. Network access is
stubbed; no test calls a live API.

## Limitations

- Similarity is not proof of plagiarism; correctly cited quotations can match.
- Online coverage depends on the configured providers, their indexes, and which
  pages `robots.txt`, paywalls or access controls allow AcadCheck to read.
  Absence of a match is not proof of originality.
- Search-result snippets are never used as evidence; only retrieved full text is
  compared.
- Semantic matches reflect shared meaning, so closely related but independently
  written work on the same topic can score moderately.
- Scanned documents are rejected; OCR is not part of this build.
- The tool does not detect AI-generated text, contract cheating or translated
  plagiarism.
- Performance is designed for one document at a time against a bounded number of
  retrieved pages, not for web-scale indexing.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| "No online search provider is available" | `ACADCHECK_ONLINE=off`, or the configured provider list is empty/unknown. |
| "0 full texts retrieved" | Candidates were paywalled, blocked by robots.txt, unsupported or timed out; the listed reasons say which. |
| "HTTP 429 (rate limit)" | A provider throttled every retry attempt; the other providers still ran. Reduce queries, raise `ACADCHECK_ONLINE_RETRY_BACKOFF_SECONDS`, or set `ACADCHECK_SEMANTIC_SCHOLAR_API_KEY`. |
| "looks like a scanned PDF" | The PDF has images but no text layer; run OCR first. |
| Semantic detector unavailable | `sentence-transformers` is not installed; run `pip install -r requirements-semantic.txt`. |
| PDF export failed | `reportlab` is missing; reinstall `requirements.txt`. |

## Data and privacy

- Documents, retrieved text and reports stay in `data/acadcheck.db` on this
  computer.
- Short quoted phrases from the submission are sent to the selected providers.
- Discovered pages are requested directly from their publishers, subject to
  `robots.txt`.
- API keys are only read from the environment.
