"""Streamlit pages for AcadCheck."""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st

from .. import repository
from ..config import Settings
from ..db import Database
from ..discovery import resolve_providers, run_online_search
from ..engine import AnalysisInputError, analyze
from ..engine.semantic import semantic_availability
from ..extraction import ExtractionError, extract_document
from ..models import (
    MATCH_EXACT,
    MATCH_SEMANTIC,
    MATCH_TFIDF,
    SOURCE_CATEGORY_ORDER,
    AnalysisResult,
    Document,
    category_label,
)
from ..reporting.pdf_report import build_report_pdf
from ..samples import SAMPLE_SUBMISSIONS
from ..textnorm import count_words
from . import theme

PAGES = ["Dashboard", "New check", "Corpus", "Report", "Settings"]

_TYPE_TONES = {
    MATCH_EXACT: ("exact", "Exact phrase"),
    MATCH_TFIDF: ("tfidf", "Word overlap (TF-IDF)"),
    MATCH_SEMANTIC: ("semantic", "Semantic (meaning)"),
}
_TYPE_BY_LABEL = {label: match_type for match_type, (_, label) in _TYPE_TONES.items()}


# ----------------------------------------------------------------------
# Infrastructure
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _database() -> Database:
    database = Database(Settings.from_env().db_path)
    database.initialize()
    return database


def _go(page: str) -> None:
    """Navigate from a button click (applied before the nav widget is built)."""
    st.session_state.pending_page = page
    st.rerun()


def _flash(message: str, tone: str = "ok") -> None:
    st.session_state.flash = (message, tone)


def _show_flash() -> None:
    flash = st.session_state.pop("flash", None)
    if flash:
        theme.info_box(flash[0], flash[1])


def _percent(result: AnalysisResult, match_type: str) -> str:
    if not result.match_percentages:
        return "—"
    return f"{result.match_percentages.get(match_type, 0.0):.1f}%"


def render() -> None:
    database = _database()
    settings = repository.effective_settings(database)
    theme.inject()

    st.session_state.setdefault("page", "Dashboard")
    st.session_state.setdefault("nav_choice", st.session_state.page)
    st.session_state.setdefault("analysis_id", None)

    # Apply button-driven navigation before the radio widget is created, so the
    # widget never overrides a selection made by the user on the previous run.
    pending = st.session_state.pop("pending_page", None)
    if pending in PAGES:
        st.session_state.page = pending
        st.session_state.nav_choice = pending

    with st.sidebar:
        theme.sidebar_brand()
        choice = st.radio(
            "Workspace",
            PAGES,
            key="nav_choice",
            label_visibility="collapsed",
        )
        st.session_state.page = choice
        theme.sidebar_footer(
            repository.count_sources(database),
            repository.count_analyses(database),
        )

    _show_flash()

    page = st.session_state.page
    if page == "Dashboard":
        _dashboard(database)
    elif page == "New check":
        _new_check(database, settings)
    elif page == "Corpus":
        _corpus(database, settings)
    elif page == "Report":
        _report(database)
    else:
        _settings_page(database, settings)


# ----------------------------------------------------------------------
# Dashboard
# ----------------------------------------------------------------------
def _dashboard(database: Database) -> None:
    stats = repository.statistics(database)
    source_count = repository.count_sources(database)

    theme.page_header(
        "Similarity overview",
        "Check submitted work against live academic databases, repositories and "
        "the open web, with an evidence trail for every comparison.",
    )
    theme.metric_row(
        [
            ("Checks completed", f"{stats['checks']:,}", "saved reports"),
            ("Average matched text", f"{stats['average']:.1f}%", "across saved checks"),
            ("Highest matched text", f"{stats['best']:.1f}%", "single saved check"),
            ("Local documents", f"{source_count:,}", "optional comparison library"),
        ]
    )

    action_columns = st.columns(2, gap="medium")
    with action_columns[0]:
        if st.button("Start a new check", type="primary"):
            _go("New check")
    with action_columns[1]:
        if st.button("Review saved reports"):
            _go("Report")

    theme.section_label("Recent checks")
    recent = repository.list_analyses(database, limit=6)
    if not recent:
        theme.info_box(
            "No checks yet. Upload a paper or paste an assignment to search for "
            "matching online sources."
        )
    else:
        rows = [
            {
                "Check": f"#{row.id}",
                "Document": row.title,
                "Matched text": f"{row.matched_percentage:.1f}%",
                "Passages": row.passage_count,
                "Sources": row.corpus_size,
                "Date": row.created_at[:16].replace("T", " "),
            }
            for row in recent
        ]
        st.dataframe(rows, hide_index=True)
        labels = {row.id: row.label for row in recent}
        selection_columns = st.columns([3, 1])
        with selection_columns[0]:
            selected = st.selectbox(
                "Saved report",
                [row.id for row in recent],
                format_func=lambda value: labels[value],
                label_visibility="collapsed",
            )
        with selection_columns[1]:
            if st.button("Open report"):
                st.session_state.analysis_id = selected
                _go("Report")

    theme.section_label("How a check works")
    steps = st.columns(3, gap="medium")
    cards = [
        (
            "1 · Search",
            "The document is split into passages and distinctive phrases are "
            "searched across academic APIs and, if configured, a web search API.",
        ),
        (
            "2 · Retrieve",
            "Accessible full text is downloaded from the discovered sources. "
            "Paywalled, blocked and robots-disallowed pages are skipped, not guessed.",
        ),
        (
            "3 · Compare",
            "Exact phrases, TF-IDF overlap and optional sentence embeddings are "
            "measured against retrieved text, with overlaps counted once.",
        ),
    ]
    for column, (heading, body) in zip(steps, cards):
        with column:
            st.markdown(
                f'<div class="ac-card"><strong>{html.escape(heading)}</strong>'
                f'<div style="color:#5b6b84;font-size:0.85rem;margin-top:6px;'
                f'line-height:1.55">{html.escape(body)}</div></div>',
                unsafe_allow_html=True,
            )

    theme.info_box(
        "Similarity is evidence, not a verdict. Online coverage depends on the "
        "providers, their indexes and which pages can be read; a low score does "
        "not prove originality."
    )


# ----------------------------------------------------------------------
# New check
# ----------------------------------------------------------------------
def _new_check(database: Database, settings: Settings) -> None:
    theme.page_header(
        "New similarity check",
        "Upload a PDF, DOCX or TXT file, or paste text. The document is compared "
        "against live online sources first.",
    )

    providers, provider_notes = resolve_providers(settings)
    source_count = repository.count_sources(database)

    upload_column, paste_column = st.columns(2, gap="large")
    with upload_column:
        theme.section_label("Upload a document")
        upload = st.file_uploader(
            "Upload a PDF, DOCX or TXT file",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
        )
        st.caption(
            f"Maximum {settings.max_file_mb:.0f} MB. Scanned PDFs are rejected "
            "with an explanation because OCR is not supported."
        )
    with paste_column:
        theme.section_label("Or paste text")
        pasted = st.text_area(
            "Paste text",
            height=186,
            placeholder="Paste an essay, report or chapter here ...",
            label_visibility="collapsed",
        )

    title = st.text_input(
        "Document title (optional)",
        placeholder="Defaults to the file name, or 'Pasted text'",
    )

    theme.section_label("Search coverage")
    if providers:
        st.caption(
            "Academic and web providers queried: "
            + ", ".join(provider.label for provider in providers)
            + f" · up to {settings.online_max_queries} focused queries, "
            f"{settings.online_max_fetch} full texts retrieved per check."
        )
    else:
        st.caption(
            "No online provider is available, so only the local repository can "
            "be used for this check."
        )
    for note in provider_notes:
        st.caption(note)

    option_columns = st.columns(3, gap="medium")
    with option_columns[0]:
        search_online = st.checkbox(
            "Search online sources",
            value=bool(providers),
            disabled=not providers,
            help=(
                "Queries academic APIs and the configured web search API, then "
                "retrieves accessible full text."
            ),
        )
    with option_columns[1]:
        use_local = st.checkbox(
            "Also compare the local library",
            value=(not providers and source_count > 0),
            disabled=source_count == 0,
            help="Optional supplementary comparison against saved documents.",
        )
    with option_columns[2]:
        semantic_available, semantic_message = semantic_availability(
            settings.semantic_model
        )
        semantic = st.checkbox(
            "Semantic similarity",
            value=bool(settings.semantic_enabled),
            help="Sentence embeddings catch paraphrases whose wording differs.",
        )
    if not semantic_available:
        st.caption(f"Semantic detection unavailable: {semantic_message}.")

    with st.expander("Sample documents for testing"):
        st.write("Load the sample corpus on the Corpus page, then try one of these files:")
        for entry in SAMPLE_SUBMISSIONS:
            st.markdown(
                f"- `data/samples/submissions/{entry['filename']}` — "
                f"{entry['description']}"
            )
        st.caption(
            "Run `python -m scripts.seed_samples` to generate PDF and DOCX copies."
        )

    if st.button("Run similarity check", type="primary"):
        _run_check(
            database,
            settings,
            upload,
            pasted,
            title,
            search_online,
            use_local,
            semantic,
        )


def _run_check(
    database: Database,
    settings: Settings,
    upload,
    pasted: str,
    title: str,
    search_online: bool,
    use_local: bool,
    semantic: bool,
) -> None:
    filename = ""
    notes: list[str] = []

    if upload is not None:
        try:
            extracted = extract_document(
                upload.name,
                upload.getvalue(),
                max_mb=settings.max_file_mb,
                max_chars=settings.max_text_chars,
            )
        except ExtractionError as error:
            st.error(str(error))
            return
        raw_text = extracted.text
        filename = upload.name
        notes = list(extracted.warnings)
        fallback_title = (
            Path(upload.name).stem.replace("_", " ").replace("-", " ").strip()
            or "Uploaded document"
        )
    elif pasted.strip():
        raw_text = pasted.strip()
        fallback_title = "Pasted text"
        if len(raw_text) > settings.max_text_chars:
            raw_text = raw_text[: settings.max_text_chars]
            notes.append(
                f"Pasted text was truncated to {settings.max_text_chars:,} characters."
            )
    else:
        st.error("Upload a document or paste some text first.")
        return

    word_count = count_words(raw_text)
    if word_count < settings.min_document_words:
        st.error(
            f"The document has {word_count} words; at least "
            f"{settings.min_document_words} are needed."
        )
        return
    if not search_online and not use_local:
        st.error("Enable online search or the local library so there is something to compare against.")
        return

    submission = Document.from_text(
        "submission",
        (title or "").strip() or fallback_title,
        raw_text,
        filename=filename,
    )
    progress = st.progress(0.0, text="Starting ...")

    def on_search(fraction: float, message: str) -> None:
        progress.progress(min(0.55, 0.55 * fraction), text=message)

    online_report = None
    sources: list[Document] = []
    if use_local:
        sources.extend(repository.load_corpus(database))
    if search_online:
        try:
            outcome = run_online_search(submission, settings, progress=on_search)
        except Exception as error:  # network or provider failure must be visible
            progress.empty()
            st.error(f"Online search failed: {error}")
            return
        sources.extend(outcome.documents)
        online_report = outcome.report
        for warning in outcome.report.warnings:
            notes.append(warning)
    elif not sources:
        progress.empty()
        st.error(
            "No source documents are available. Add local sources or enable online search."
        )
        return

    def on_analyze(fraction: float, message: str) -> None:
        base = 0.55 if search_online else 0.0
        span = 0.45 if search_online else 1.0
        progress.progress(min(1.0, base + span * fraction), text=message)

    try:
        result = analyze(
            submission,
            sources,
            settings,
            include_semantic=semantic,
            warnings=notes,
            progress=on_analyze,
            online=online_report,
        )
    except AnalysisInputError as error:
        progress.empty()
        st.error(str(error))
        return

    analysis_id = repository.save_analysis(
        database, result, settings, raw_text=raw_text, filename=filename
    )
    progress.empty()
    st.session_state.analysis_id = analysis_id
    _flash(
        f"Check #{analysis_id} saved: {result.matched_percentage:.1f}% matched text "
        f"across {len(result.passages)} passage(s) from "
        f"{result.online_fetched} retrieved online source(s)."
    )
    _go("Report")


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def _report(database: Database) -> None:
    rows = repository.list_analyses(database, limit=50)
    if not rows:
        theme.page_header("Similarity report", "No report has been generated yet.")
        theme.info_box(
            "Run a check first; every result is stored locally and can be reopened here."
        )
        if st.button("Start a new check", type="primary"):
            _go("New check")
        return

    theme.page_header(
        "Similarity report",
        "Evidence from a stored analysis, with the online sources that were read.",
    )

    labels = {row.id: row.label for row in rows}
    ids = [row.id for row in rows]
    remembered = st.session_state.get("analysis_id")
    default = remembered if remembered in labels else ids[0]
    selected = st.selectbox(
        "Saved check",
        ids,
        index=ids.index(default),
        format_func=lambda value: labels[value],
    )
    st.session_state.analysis_id = selected

    record = repository.get_analysis(database, selected)
    if record is None:
        st.error("That report could not be loaded.")
        return
    result = record.result

    theme.page_header(
        result.submission_title,
        f"Checked {result.created_at[:16].replace('T', ' ')} UTC · "
        f"{result.corpus_size} source document(s) compared · "
        f"{result.online_fetched} retrieved online · "
        f"{result.word_count:,} words · {result.elapsed_seconds:.1f}s",
    )
    theme.metric_row(
        [
            ("Matched text", f"{result.matched_percentage:.1f}%", "unique matched characters"),
            ("Exact phrase", _percent(result, MATCH_EXACT), "verbatim copying"),
            ("Lexical (TF-IDF)", _percent(result, MATCH_TFIDF), "shared vocabulary"),
            ("Semantic", _percent(result, MATCH_SEMANTIC), "shared meaning"),
        ]
    )
    theme.metric_row(
        [
            ("Online candidates", f"{result.online_discovered:,}", "discovered by providers"),
            ("Full texts read", f"{result.online_fetched:,}", "pages actually compared"),
            ("Online sources matched", f"{result.online_verified:,}", "with verified passages"),
            ("Evidence passages", f"{len(result.passages):,}", "after overlap removal"),
        ]
    )

    if result.matched_percentage >= 25:
        tone = "danger"
        headline = "Substantial overlap with retrieved sources"
    elif result.matched_percentage >= 10:
        tone = "warn"
        headline = "Noticeable overlap with retrieved sources"
    elif result.matched_percentage > 0:
        tone = "ok"
        headline = "Limited overlap with retrieved sources"
    else:
        tone = "ok"
        headline = "No overlap found in the retrieved sources"
    theme.info_box(
        f"{headline}: {result.matched_percentage:.1f}% of the document's word "
        "characters appear in matching passages. This is evidence for review, not "
        "a plagiarism verdict; check the passages and sources before drawing "
        "conclusions.",
        tone,
    )

    for warning in result.warnings:
        st.caption(f"Note: {warning}")

    sources_tab, passages_tab, online_tab, method_tab = st.tabs(
        ["Sources", "Matching passages", "Online coverage", "Method & limits"]
    )

    with sources_tab:
        _render_sources(result)
    with passages_tab:
        _render_passages(result)
    with online_tab:
        _render_online(result)
    with method_tab:
        _render_method(record.id, result)


def _render_sources(result: AnalysisResult) -> None:
    if not result.sources:
        theme.info_box(
            "No source document produced evidence at these thresholds. That is "
            "not proof of originality."
        )
        return

    grouped: dict[str, list] = {}
    for source in result.sources:
        grouped.setdefault(source.category or "", []).append(source)

    for category in list(SOURCE_CATEGORY_ORDER) + [""]:
        items = grouped.get(category)
        if not items:
            continue
        theme.section_label(
            category_label(category) if category else "Local repository"
        )
        rows = [
            {
                "Source": source.title,
                "Matched words": source.matched_words,
                "% of submission": f"{source.matched_percentage:.1f}%",
                "Document similarity": f"{source.document_similarity:.3f}",
                "Passages": source.passages,
                "Published": source.publication_date or "—",
                "Retrieved": (source.retrieved_at or "")[:16].replace("T", " ") or "—",
                "URL": source.url,
            }
            for source in items
        ]
        st.dataframe(
            rows,
            hide_index=True,
            column_config={
                "URL": st.column_config.LinkColumn("URL", display_text="Open source")
            },
        )

    st.caption(
        "Whole-document similarity is a TF-IDF cosine used for ranking only. "
        "Unrelated academic writing can share enough vocabulary for a moderate "
        "score, so it is not matched-text evidence."
    )


def _render_passages(result: AnalysisResult) -> None:
    if not result.passages:
        theme.info_box(
            "No passage reached the configured thresholds. Nothing was found in "
            "the compared sources; this does not prove originality."
        )
        return

    filter_columns = st.columns([1, 1, 2], gap="medium")
    with filter_columns[0]:
        options = ["All types"] + [label for _, label in _TYPE_TONES.values()]
        chosen_label = st.selectbox("Match type", options, index=0)
    with filter_columns[1]:
        minimum = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)
    chosen_type = None if chosen_label == "All types" else _TYPE_BY_LABEL.get(chosen_label)

    visible = [
        passage
        for passage in result.passages
        if (chosen_type is None or passage.match_type == chosen_type)
        and passage.confidence >= minimum
    ]
    st.caption(f"Showing {len(visible)} of {len(result.passages)} passage(s).")

    for passage in visible:
        tone, label = _TYPE_TONES.get(
            passage.match_type, ("neutral", passage.match_type)
        )
        source_meta = passage.source_title
        if passage.source_category:
            source_meta += f" · {passage.category_label}"
        st.markdown(
            f'<div class="ac-passage-head">'
            f"{theme.badge(label, tone)}"
            f'<span class="ac-passage-conf">confidence {passage.confidence:.2f}</span>'
            f'<span class="ac-passage-src">{html.escape(source_meta)}</span></div>',
            unsafe_allow_html=True,
        )
        if passage.source_url:
            st.markdown(
                f'<a href="{html.escape(passage.source_url, quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">'
                f"{html.escape(passage.source_url)}</a>",
                unsafe_allow_html=True,
            )
        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown(
                f'<div class="ac-quote-label">Your text · line '
                f"{passage.submission_line}</div>"
                f'<div class="ac-quote">{html.escape(passage.submission_text)}</div>',
                unsafe_allow_html=True,
            )
        with right:
            st.markdown(
                f'<div class="ac-quote-label">Source text · line '
                f"{passage.source_line}</div>"
                f'<div class="ac-quote">{html.escape(passage.source_text)}</div>',
                unsafe_allow_html=True,
            )
        st.caption(passage.note)
        st.divider()


def _render_online(result: AnalysisResult) -> None:
    theme.info_box(
        "Only pages whose full text was retrieved are compared. Search-result "
        "snippets are leads: they never contribute to a similarity percentage.",
        "warn",
    )
    st.caption(result.discovery_status)
    if result.provider_stats:
        theme.section_label("Provider activity")
        st.dataframe(
            [
                {
                    "Provider": record.label,
                    "Queries": record.queries,
                    "Results returned": record.results,
                    "Failed requests": record.failures,
                    "Last error": record.error or "—",
                }
                for record in result.provider_stats
            ],
            hide_index=True,
        )
        st.caption(
            "Rate limits (HTTP 429), timeouts and transient server errors are "
            "retried a bounded number of times with exponential backoff before "
            "they are counted as failures."
        )
    elif result.providers:
        st.markdown("**Providers queried:** " + ", ".join(result.providers))
    if result.search_queries:
        with st.expander("Focused search queries"):
            for query in result.search_queries:
                st.markdown(f"- {query}")

    if not result.discovered:
        theme.info_box(
            "Every discovered candidate that was attempted could be read, or no "
            "extra candidate was found."
        )
        return

    theme.section_label("Discovered but not read")
    st.caption(
        "These links were returned by the providers but could not be retrieved "
        "(paywall, robots policy, unsupported format, limit or error). They are "
        "not evidence of matching text."
    )
    rows = [
        {
            "Source": item.title,
            "Provider": item.provider,
            "Category": category_label(item.category) if item.category else "—",
            "Why it was not read": item.note,
            "URL": item.url,
        }
        for item in result.discovered
    ]
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "URL": st.column_config.LinkColumn("URL", display_text="Open link")
        },
    )


def _render_method(analysis_id: int, result: AnalysisResult) -> None:
    status_rows = [
        {
            "Component": "Online source discovery",
            "Status": "ran" if result.online_fetched or result.online_discovered else "not run",
            "Detail": result.discovery_status,
        },
        {
            "Component": "Exact phrase matching",
            "Status": "ran" if result.passages else "ran (no matches)",
            "Detail": f"{sum(1 for p in result.passages if p.match_type == MATCH_EXACT)} passage(s)",
        },
        {
            "Component": "TF-IDF word overlap",
            "Status": "ran",
            "Detail": f"{sum(1 for p in result.passages if p.match_type == MATCH_TFIDF)} passage(s)",
        },
        {
            "Component": "Semantic similarity",
            "Status": "ran" if result.semantic_status.startswith("ran") else "not run",
            "Detail": result.semantic_status,
        },
    ]
    st.dataframe(status_rows, hide_index=True)

    if result.match_percentages:
        breakdown = [
            {
                "Detector": _TYPE_TONES.get(match_type, ("", match_type))[1],
                "Share of document": f"{value:.1f}%",
            }
            for match_type, value in result.match_percentages.items()
        ]
        st.markdown("**Matched text by detector**")
        st.dataframe(breakdown, hide_index=True)
        st.caption(
            "Shares are measured after overlap removal: words claimed by a "
            "stronger detector (exact > TF-IDF > semantic) are not counted again, "
            "so they add up to the overall matched text."
        )

    threshold_rows = [
        {"Threshold": key.replace("_", " "), "Value": value}
        for key, value in (result.thresholds or {}).items()
    ]
    if threshold_rows:
        st.markdown("**Thresholds recorded with this report**")
        st.dataframe(threshold_rows, hide_index=True)

    st.markdown("**How the numbers are produced**")
    st.markdown(
        "- Focused phrases from the submission are searched across the configured "
        "academic APIs and web search API; results are de-duplicated.\n"
        "- Accessible full text is retrieved (robots.txt respected; paywalls and "
        "blocked pages skipped) and is the only text compared.\n"
        "- Exact phrases are located with word n-gram fingerprints and verified "
        "token by token.\n"
        "- TF-IDF compares sentences with weighted 1-2 word terms; semantic "
        "similarity compares sentence embeddings.\n"
        "- Matched text is the union of covered word characters; overlapping "
        "matches are resolved so one passage is never counted twice."
    )

    st.markdown("**Limitations**")
    st.markdown(
        "- Similarity is not proof of plagiarism; legitimate quoting with "
        "citations can overlap.\n"
        "- Online coverage depends on provider indexes and on which pages "
        "robots.txt, paywalls or access controls allow; absence of a match is "
        "not proof of originality.\n"
        "- Search-result snippets are never used as evidence; only retrieved "
        "full text is compared.\n"
        "- Scanned documents are rejected because OCR is not supported.\n"
        "- Semantic matches reflect shared meaning, so closely related but "
        "independently written work on the same topic can score moderately.\n"
        "- The tool does not detect AI-generated text, contract cheating or "
        "translated plagiarism."
    )

    download_columns = st.columns(2, gap="medium")
    with download_columns[0]:
        try:
            pdf_bytes = build_report_pdf(result)
            st.download_button(
                "Download PDF report",
                data=pdf_bytes,
                file_name=f"acadcheck-report-{analysis_id}.pdf",
                mime="application/pdf",
                type="primary",
            )
        except Exception as error:  # reportlab failed: explain rather than pretend
            st.error(f"The PDF report could not be generated: {error}")
    with download_columns[1]:
        st.download_button(
            "Download JSON data",
            data=json.dumps(result.to_dict(), indent=2, ensure_ascii=False).encode(
                "utf-8"
            ),
            file_name=f"acadcheck-report-{analysis_id}.json",
            mime="application/json",
        )


# ----------------------------------------------------------------------
# Corpus (optional supplementary library)
# ----------------------------------------------------------------------
def _corpus(database: Database, settings: Settings) -> None:
    theme.page_header(
        "Local comparison library",
        "Optional supplementary documents. Online search remains the primary "
        "detection mechanism.",
    )
    sources = repository.list_sources(database)
    theme.metric_row(
        [
            ("Local documents", f"{len(sources):,}", "stored locally"),
            ("Total words", f"{sum(s.word_count for s in sources):,}", "searchable"),
            (
                "Sample sources",
                f"{sum(1 for s in sources if s.kind == 'sample'):,}",
                "from the bundled corpus",
            ),
        ]
    )

    if st.button("Load the bundled sample corpus"):
        added = repository.seed_sample_corpus(database)
        _flash(f"Loaded {added} sample source document(s).")
        st.rerun()

    form_columns = st.columns(2, gap="large")

    with form_columns[0]:
        theme.section_label("Add a source file")
        with st.form("source_upload", clear_on_submit=True):
            upload = st.file_uploader(
                "PDF, DOCX or TXT", type=["pdf", "docx", "txt"], key="source_file"
            )
            source_title = st.text_input("Title")
            meta_columns = st.columns(2)
            with meta_columns[0]:
                author = st.text_input("Author")
            with meta_columns[1]:
                year = st.text_input("Year")
            submitted = st.form_submit_button("Add source", type="primary")
        if submitted:
            if upload is None:
                st.error("Choose a file first.")
            elif not source_title.strip():
                st.error("Enter a title for the source.")
            else:
                _add_source_file(
                    database, settings, upload, source_title, author, year
                )

    with form_columns[1]:
        theme.section_label("Paste a source")
        with st.form("source_paste", clear_on_submit=True):
            pasted = st.text_area("Text", height=170)
            pasted_title = st.text_input("Title", key="paste_title")
            meta_columns = st.columns(2)
            with meta_columns[0]:
                pasted_author = st.text_input("Author", key="paste_author")
            with meta_columns[1]:
                pasted_year = st.text_input("Year", key="paste_year")
            submitted = st.form_submit_button("Add pasted source")
        if submitted:
            if not pasted_title.strip():
                st.error("Enter a title for the source.")
            elif count_words(pasted) < 10:
                st.error("The pasted text is too short to compare against.")
            else:
                try:
                    repository.add_source(
                        database,
                        title=pasted_title,
                        raw_text=pasted,
                        author=pasted_author,
                        year=pasted_year,
                        kind="paste",
                    )
                except ValueError as error:
                    st.error(str(error))
                else:
                    _flash(f"Added '{pasted_title}'.")
                    st.rerun()

    theme.section_label("Stored sources")
    if not sources:
        theme.info_box(
            "No local sources yet. Online search does not need them; add files "
            "only if you want supplementary local comparison."
        )
        return

    st.dataframe(
        [
            {
                "Source": source.title,
                "Author": source.author,
                "Year": source.year,
                "Words": source.word_count,
                "Origin": source.kind,
                "Added": source.created_at[:16].replace("T", " "),
            }
            for source in sources
        ],
        hide_index=True,
    )

    labels = {source.id: f"#{source.id} · {source.title}" for source in sources}
    removal_columns = st.columns([3, 1])
    with removal_columns[0]:
        selected = st.selectbox(
            "Remove a source",
            list(labels),
            format_func=lambda value: labels[value],
        )
    with removal_columns[1]:
        if st.button("Remove source"):
            repository.delete_source(database, selected)
            _flash("Source removed. Saved reports keep the passages they recorded.")
            st.rerun()
    st.caption(
        "Removing a source does not change existing reports; they keep the "
        "evidence they captured."
    )


def _add_source_file(
    database: Database,
    settings: Settings,
    upload,
    title: str,
    author: str,
    year: str,
) -> None:
    try:
        extracted = extract_document(
            upload.name,
            upload.getvalue(),
            max_mb=settings.max_file_mb,
            max_chars=settings.max_text_chars,
        )
    except ExtractionError as error:
        st.error(str(error))
        return
    try:
        repository.add_source(
            database,
            title=title,
            raw_text=extracted.text,
            author=author,
            year=year,
            kind="upload",
            filename=upload.name,
        )
    except ValueError as error:
        st.error(str(error))
        return
    _flash(f"Added '{title}' ({extracted.kind}).")
    st.rerun()


# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
def _settings_page(database: Database, settings: Settings) -> None:
    theme.page_header(
        "Settings",
        "Search depth, matching thresholds and integration status. Values are "
        "stored locally and recorded in every report.",
    )
    semantic_available, semantic_message = semantic_availability(settings.semantic_model)
    providers, provider_notes = resolve_providers(settings)
    theme.metric_row(
        [
            (
                "Web search API",
                "Configured" if settings.web_search_configured else "Not configured",
                settings.search_provider if settings.web_search_configured else "academic APIs only",
            ),
            ("Active providers", f"{len(providers)}", ", ".join(p.name for p in providers) or "none"),
            (
                "Semantic module",
                "Installed" if semantic_available else "Not installed",
                settings.semantic_model.split("/")[-1],
            ),
        ]
    )
    for note in provider_notes:
        st.caption(note)

    with st.form("thresholds"):
        theme.section_label("Matching thresholds")
        left, right = st.columns(2, gap="large")
        with left:
            exact_ngram = st.number_input(
                "Exact-phrase n-gram (words)",
                min_value=3,
                max_value=12,
                value=int(settings.exact_ngram_words),
                step=1,
            )
            min_exact = st.number_input(
                "Minimum exact phrase length (words)",
                min_value=3,
                max_value=60,
                value=int(settings.min_exact_phrase_words),
                step=1,
            )
            tfidf_threshold = st.slider(
                "TF-IDF passage threshold",
                0.05,
                0.95,
                float(settings.tfidf_passage_threshold),
                0.01,
            )
            min_passage = st.number_input(
                "Minimum passage length (words)",
                min_value=3,
                max_value=60,
                value=int(settings.min_passage_words),
                step=1,
            )
        with right:
            semantic_threshold = st.slider(
                "Semantic passage threshold",
                0.30,
                0.99,
                float(settings.semantic_threshold),
                0.01,
            )
            semantic_enabled = st.checkbox(
                "Enable semantic comparison by default",
                value=bool(settings.semantic_enabled),
            )
            online_max_queries = st.number_input(
                "Focused queries per check",
                min_value=1,
                max_value=20,
                value=int(settings.online_max_queries),
            )
            results_per_provider = st.number_input(
                "Results per provider",
                min_value=1,
                max_value=20,
                value=int(settings.online_results_per_provider),
            )

        theme.section_label("Online retrieval")
        online_columns = st.columns(2, gap="large")
        with online_columns[0]:
            max_fetch = st.number_input(
                "Full texts retrieved per check",
                min_value=0,
                max_value=40,
                value=int(settings.online_max_fetch),
            )
            min_page_words = st.number_input(
                "Minimum words for a retrieved page",
                min_value=10,
                max_value=300,
                value=int(settings.online_min_page_words),
            )
        with online_columns[1]:
            expand_queries = st.checkbox(
                "Run one extra query round when sources are found",
                value=bool(settings.online_expand_queries),
            )
            cache_enabled = st.checkbox(
                "Cache search results and pages",
                value=bool(settings.cache_enabled),
            )
            cache_ttl = st.number_input(
                "Cache lifetime (hours)",
                min_value=0.0,
                max_value=168.0,
                value=float(settings.cache_ttl_hours),
                step=1.0,
            )
        provider_list = st.text_input(
            "Providers (comma separated, empty = automatic)",
            value=settings.online_providers or "",
            placeholder="openalex, crossref, arxiv, europe_pmc",
            help="Available: semantic_scholar, crossref, openalex, arxiv, "
            "europe_pmc, brave, serper, tavily, generic.",
        )
        saved = st.form_submit_button("Save settings", type="primary")

    if saved:
        repository.set_overrides(
            database,
            {
                "exact_ngram_words": int(exact_ngram),
                "min_exact_phrase_words": int(min_exact),
                "tfidf_passage_threshold": float(tfidf_threshold),
                "min_passage_words": int(min_passage),
                "semantic_threshold": float(semantic_threshold),
                "semantic_enabled": bool(semantic_enabled),
                "online_max_queries": int(online_max_queries),
                "online_results_per_provider": int(results_per_provider),
                "online_max_fetch": int(max_fetch),
                "online_min_page_words": int(min_page_words),
                "online_expand_queries": bool(expand_queries),
                "online_providers": str(provider_list).strip(),
                "cache_enabled": bool(cache_enabled),
                "cache_ttl_hours": float(cache_ttl),
            },
        )
        _flash("Settings saved; new checks use them immediately.")
        st.rerun()

    if st.button("Reset to environment defaults"):
        repository.clear_overrides(database)
        _flash("Stored overrides cleared.")
        st.rerun()

    theme.section_label("Integration status")
    st.caption(f"Semantic module: {semantic_message}.")
    st.caption(
        "Academic APIs (Semantic Scholar, Crossref, OpenAlex, arXiv, Europe PMC) "
        "need no key. The optional web search API uses "
        "ACADCHECK_SEARCH_PROVIDER and ACADCHECK_SEARCH_API_KEY."
    )

    with st.expander("Environment configuration"):
        st.markdown(
            "- `ACADCHECK_SEARCH_PROVIDER` — `brave`, `serper`, `tavily` or "
            "`generic` for web results.\n"
            "- `ACADCHECK_SEARCH_API_KEY` — key for the web provider, read only "
            "from the environment.\n"
            "- `ACADCHECK_SEARCH_ENDPOINT` — required for the `generic` provider.\n"
            "- `ACADCHECK_ONLINE_PROVIDERS` — comma-separated provider subset.\n"
            "- `ACADCHECK_ONLINE` — `on`/`off` for online search.\n"
            "- `ACADCHECK_ONLINE_MAX_QUERIES` · `ACADCHECK_ONLINE_MAX_FETCH` — "
            "search depth.\n"
            "- `ACADCHECK_ONLINE_CONTACT_EMAIL` — polite contact for Crossref/OpenAlex.\n"
            "- `ACADCHECK_SEMANTIC` — `on`/`off` for semantic comparison.\n"
            "- `ACADCHECK_SEMANTIC_THRESHOLD` · `ACADCHECK_TFIDF_PASSAGE_THRESHOLD` — "
            "matching thresholds.\n"
            "- `ACADCHECK_CACHE_TTL_HOURS` · `ACADCHECK_CACHE_ENABLED` — response cache.\n"
            "- `ACADCHECK_DB_PATH` — location of the SQLite database."
        )
        st.caption(
            "Search API keys are never stored in the database, written to a "
            "report or printed in logs."
        )

    theme.info_box(
        "Lower thresholds surface weaker evidence; higher thresholds reduce "
        "false positives. Whatever you choose is written into each report so a "
        "result can be reproduced."
    )
