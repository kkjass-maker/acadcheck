"""Exportable PDF similarity report.

The report is generated from an existing :class:`AnalysisResult` only; it never
recomputes or embellishes scores. Every quote comes from text that was actually
retrieved and compared, and every online passage carries its source URL.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Sequence
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ..models import MATCH_TYPE_LABELS, AnalysisResult, category_label

__all__ = ["build_report_pdf"]

NAVY = colors.HexColor("#0b1f3a")
BLUE = colors.HexColor("#2563eb")
GREY = colors.HexColor("#5b6b84")
LIGHT = colors.HexColor("#eef2f9")
LINE = colors.HexColor("#d8e0ec")
BODY = colors.HexColor("#20304a")

CONTENT_WIDTH = A4[0] - 36 * mm


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ACTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "ACSub",
            fontName="Helvetica",
            fontSize=9,
            leading=12.5,
            textColor=GREY,
            spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "ACH2",
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=NAVY,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "ACBody",
            fontName="Helvetica",
            fontSize=9,
            leading=12.5,
            textColor=BODY,
            spaceAfter=4,
        ),
        "small": ParagraphStyle(
            "ACSmall",
            fontName="Helvetica",
            fontSize=7.8,
            leading=10.4,
            textColor=GREY,
            spaceAfter=3,
        ),
        "quote": ParagraphStyle(
            "ACQuote",
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.4,
            textColor=NAVY,
        ),
        "cell": ParagraphStyle(
            "ACCell",
            fontName="Helvetica",
            fontSize=7.8,
            leading=10.2,
            textColor=NAVY,
        ),
        "cell_head": ParagraphStyle(
            "ACCellHead",
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9.6,
            textColor=colors.white,
        ),
    }


def _safe(text: object, limit: int = 1600) -> str:
    value = " ".join(str(text or "").split())
    if len(value) > limit:
        value = value[: limit - 1].rstrip() + "…"
    return value.encode("cp1252", "replace").decode("cp1252")


def _paragraph(text: object, style: ParagraphStyle, limit: int = 1600) -> Paragraph:
    return Paragraph(escape(_safe(text, limit)), style)


def _link_markup(url: str, label: str, limit: int = 120) -> str:
    safe_label = escape(_safe(label or url, limit))
    if not url:
        return safe_label
    safe_url = escape(url, {'"': "&quot;"})
    return f'<link href="{safe_url}" color="#2563eb">{safe_label}</link>'


def _link(url: str, label: str, style: ParagraphStyle, limit: int = 120) -> Paragraph:
    return Paragraph(_link_markup(url, label, limit), style)


def _decorate(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 15 * mm, A4[0] - 18 * mm, 15 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(GREY)
    canvas.drawString(18 * mm, 9.5 * mm, "AcadCheck · online similarity report")
    canvas.drawRightString(A4[0] - 18 * mm, 9.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _table(rows: Sequence[Sequence[object]], widths: Sequence[float], styles, header: bool = True) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
    ]
    if header:
        commands += [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ]
        for index in range(1, len(rows)):
            if index % 2 == 0:
                commands.append(("BACKGROUND", (0, index), (-1, index), LIGHT))
    else:
        for index in range(len(rows)):
            if index % 2 == 1:
                commands.append(("BACKGROUND", (0, index), (-1, index), LIGHT))
    table.setStyle(TableStyle(commands))
    return table


def _percent(result: AnalysisResult, match_type: str) -> str:
    if not result.match_percentages:
        return "not recorded"
    return f"{result.match_percentages.get(match_type, 0.0):.1f}%"


def build_report_pdf(
    result: AnalysisResult, generated_at: str | None = None
) -> bytes:
    """Render the analysis as a PDF and return the bytes."""
    styles = _styles()
    stamp = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    flow: list[object] = []

    flow.append(_paragraph("AcadCheck similarity report", styles["title"]))
    flow.append(_paragraph(result.submission_title, styles["subtitle"], limit=300))
    flow.append(
        _paragraph(
            f"Analysis recorded {result.created_at.replace('T', ' ')} UTC · "
            f"report generated {stamp.replace('T', ' ')} UTC · "
            f"{result.word_count:,} words compared against {result.corpus_size} "
            f"source document(s), {result.online_fetched} of them retrieved online.",
            styles["small"],
            limit=600,
        )
    )

    # ------------------------------------------------------------------
    flow.append(_paragraph("Summary", styles["h2"]))
    summary_rows = [
        [
            Paragraph("Measure", styles["cell_head"]),
            Paragraph("Value", styles["cell_head"]),
            Paragraph("What it means", styles["cell_head"]),
        ],
        [
            _paragraph("Matched text", styles["cell"]),
            _paragraph(f"{result.matched_percentage:.1f}%", styles["cell"]),
            _paragraph(
                "Share of the document's word characters covered by at least one "
                "matching passage. Overlaps are removed, so a passage is never "
                "counted twice.",
                styles["cell"],
                400,
            ),
        ],
        [
            _paragraph("Exact phrase", styles["cell"]),
            _paragraph(_percent(result, "exact_phrase"), styles["cell"]),
            _paragraph(
                "Verbatim copied passages, verified word by word against "
                "retrieved source text.",
                styles["cell"],
                400,
            ),
        ],
        [
            _paragraph("Lexical (TF-IDF)", styles["cell"]),
            _paragraph(_percent(result, "tfidf"), styles["cell"]),
            _paragraph(
                "Sentences with closely shared weighted vocabulary; wording may "
                "differ. Counted only where no stronger match covers the words.",
                styles["cell"],
                400,
            ),
        ],
        [
            _paragraph("Semantic", styles["cell"]),
            _paragraph(_percent(result, "semantic"), styles["cell"]),
            _paragraph(
                "Sentences whose meaning is close even though the wording "
                "differs. Counted only where no stronger match covers the words.",
                styles["cell"],
                400,
            ),
        ],
        [
            _paragraph("Matched words", styles["cell"]),
            _paragraph(f"{result.matched_words:,} of {result.word_count:,}", styles["cell"]),
            _paragraph("Words inside matching passages, counted once each.", styles["cell"], 400),
        ],
        [
            _paragraph("Evidence passages", styles["cell"]),
            _paragraph(f"{len(result.passages):,}", styles["cell"]),
            _paragraph("Distinct matched passages kept after overlap resolution.", styles["cell"], 400),
        ],
        [
            _paragraph("Online candidates discovered", styles["cell"]),
            _paragraph(f"{result.online_discovered:,}", styles["cell"]),
            _paragraph(
                "Unique sources returned by the configured search providers.",
                styles["cell"],
                400,
            ),
        ],
        [
            _paragraph("Online full texts retrieved", styles["cell"]),
            _paragraph(f"{result.online_fetched:,}", styles["cell"]),
            _paragraph(
                "Pages whose text was actually downloaded and compared. Snippets "
                "are never used as evidence.",
                styles["cell"],
                400,
            ),
        ],
        [
            _paragraph("Sources with matching passages", styles["cell"]),
            _paragraph(f"{result.online_verified:,} online", styles["cell"]),
            _paragraph(
                "Retrieved sources linked to at least one verified passage.",
                styles["cell"],
                400,
            ),
        ],
        [
            _paragraph("Semantic detector", styles["cell"]),
            _paragraph(_safe(result.semantic_status, 200), styles["cell"]),
            _paragraph(
                "Optional sentence-embedding comparison; reported separately "
                "from verbatim matches.",
                styles["cell"],
                400,
            ),
        ],
        [
            _paragraph("Online search", styles["cell"]),
            _paragraph(_safe(result.discovery_status, 300), styles["cell"]),
            _paragraph(
                "Which providers ran, how many queries were issued and what "
                "could not be retrieved.",
                styles["cell"],
                400,
            ),
        ],
    ]
    flow.append(_table(summary_rows, [36 * mm, 34 * mm, CONTENT_WIDTH - 70 * mm], styles))
    flow.append(Spacer(1, 6))

    flow.append(
        _paragraph(
            "A similarity score is evidence, not a verdict. A high score shows "
            "that text overlaps a retrieved source; it does not by itself "
            "establish plagiarism, and a low score does not prove originality. "
            "Interpret every number together with the passages below.",
            styles["body"],
        )
    )
    flow.append(
        _paragraph(
            "Coverage: this report reflects only the sources that were actually "
            "retrieved and could be read. Public search engines and open APIs "
            "index a fraction of published and unpublished work, so absence of "
            "a match is not proof of originality.",
            styles["small"],
        )
    )

    # ------------------------------------------------------------------
    flow.append(_paragraph("Source coverage", styles["h2"]))
    if result.sources:
        source_rows = [
            [
                Paragraph("Source", styles["cell_head"]),
                Paragraph("Category", styles["cell_head"]),
                Paragraph("Matched words", styles["cell_head"]),
                Paragraph("%", styles["cell_head"]),
                Paragraph("URL", styles["cell_head"]),
            ]
        ]
        for source in result.sources:
            source_rows.append(
                [
                    _paragraph(
                        f"{source.title} — {source.citation}", styles["cell"], 220
                    ),
                    _paragraph(
                        category_label(source.category) if source.category else "Local repository",
                        styles["cell"],
                        60,
                    ),
                    _paragraph(f"{source.matched_words:,}", styles["cell"]),
                    _paragraph(f"{source.matched_percentage:.1f}%", styles["cell"]),
                    _link(source.url, source.url or "local document", styles["cell"], 90),
                ]
            )
        flow.append(
            _table(
                source_rows,
                [66 * mm, 30 * mm, 20 * mm, 12 * mm, CONTENT_WIDTH - 128 * mm],
                styles,
            )
        )
        flow.append(
            _paragraph(
                "Whole-document TF-IDF similarity is reported for ranking only; "
                "it can be moderate for unrelated academic writing that shares "
                "vocabulary, so it is not used as matched-text evidence.",
                styles["small"],
            )
        )
    else:
        flow.append(_paragraph("No source document produced evidence.", styles["body"]))

    # ------------------------------------------------------------------
    flow.append(_paragraph("Matching passages", styles["h2"]))
    if not result.passages:
        flow.append(
            _paragraph(
                "No passage reached the configured thresholds. Nothing was found "
                "in the compared sources; this is not proof of originality.",
                styles["body"],
            )
        )
    else:
        for passage in result.passages[:80]:
            type_label = MATCH_TYPE_LABELS.get(passage.match_type, passage.match_type)
            source_kind = (
                category_label(passage.source_category)
                if passage.source_category
                else "local repository"
            )
            header = _paragraph(
                f"Passage {passage.index} · {type_label} · confidence "
                f"{passage.confidence:.2f} · {source_kind} · submission line "
                f"{passage.submission_line}",
                styles["small"],
                limit=400,
            )
            source_line = _link(
                passage.source_url,
                passage.source_title or "(source title unavailable)",
                styles["small"],
                160,
            )
            left = _paragraph(passage.submission_text, styles["quote"], limit=1200)
            right = _paragraph(
                passage.source_text or "(source text unavailable)",
                styles["quote"],
                limit=1200,
            )
            pair = Table(
                [
                    [
                        Paragraph("Your text", styles["cell_head"]),
                        Paragraph("Source text", styles["cell_head"]),
                    ],
                    [left, right],
                ],
                colWidths=[CONTENT_WIDTH / 2, CONTENT_WIDTH / 2],
            )
            pair.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                        ("BACKGROUND", (0, 1), (-1, 1), LIGHT),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 1), (-1, 1), 6),
                        ("RIGHTPADDING", (0, 1), (-1, 1), 6),
                        ("TOPPADDING", (0, 1), (-1, 1), 5),
                        ("BOTTOMPADDING", (0, 1), (-1, 1), 5),
                        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
                    ]
                )
            )
            meta = _paragraph(
                "Retrieved " + (passage.source_retrieved_at or "unknown")
                + (" · published " + passage.source_publication_date
                   if passage.source_publication_date else ""),
                styles["small"],
                limit=200,
            )
            flow.append(
                KeepTogether(
                    [header, source_line, pair, meta, _paragraph(passage.note, styles["small"], 400), Spacer(1, 5)]
                )
            )

        if len(result.passages) > 80:
            flow.append(
                _paragraph(
                    f"{len(result.passages) - 80} further passages are available "
                    "in the interactive report.",
                    styles["small"],
                )
            )

    # ------------------------------------------------------------------
    flow.append(_paragraph("Online search coverage", styles["h2"]))
    flow.append(_paragraph(result.discovery_status, styles["small"], limit=1200))
    if result.provider_stats:
        provider_rows = [
            [
                Paragraph("Provider", styles["cell_head"]),
                Paragraph("Queries", styles["cell_head"]),
                Paragraph("Results", styles["cell_head"]),
                Paragraph("Failed requests", styles["cell_head"]),
                Paragraph("Last error", styles["cell_head"]),
            ]
        ]
        for record in result.provider_stats:
            provider_rows.append(
                [
                    _paragraph(record.label, styles["cell"], 120),
                    _paragraph(f"{record.queries:,}", styles["cell"]),
                    _paragraph(f"{record.results:,}", styles["cell"]),
                    _paragraph(f"{record.failures:,}", styles["cell"]),
                    _paragraph(record.error or "—", styles["cell"], 200),
                ]
            )
        flow.append(
            _table(
                provider_rows,
                [40 * mm, 18 * mm, 20 * mm, 26 * mm, CONTENT_WIDTH - 104 * mm],
                styles,
            )
        )
        flow.append(
            _paragraph(
                "Rate limits, timeouts and transient server errors are retried "
                "with exponential backoff; failed requests are reported here "
                "rather than hidden.",
                styles["small"],
            )
        )
        flow.append(Spacer(1, 6))
    elif result.providers:
        flow.append(
            _paragraph(
                "Providers queried: " + ", ".join(result.providers),
                styles["small"],
                limit=400,
            )
        )
    if result.search_queries:
        flow.append(
            _paragraph(
                "Focused queries: " + " · ".join(result.search_queries),
                styles["small"],
                limit=900,
            )
        )
    if result.discovered:
        flow.append(
            _paragraph(
                "Discovered sources that were not read (leads only, not used as "
                "evidence):",
                styles["small"],
            )
        )
        for item in result.discovered[:40]:
            category = category_label(item.category) if item.category else "unclassified"
            flow.append(
                Paragraph(
                    f"{_link_markup(item.url, item.title, 160)} "
                    f'<font color="#5b6b84">({escape(_safe(item.provider, 40))} · '
                    f"{escape(category)})</font>",
                    styles["body"],
                )
            )
            flow.append(_paragraph(item.note, styles["small"], limit=300))
            flow.append(Spacer(1, 3))
    else:
        flow.append(
            _paragraph(
                "Every discovered candidate that was attempted could be read, or "
                "no candidate was found.",
                styles["small"],
            )
        )

    # ------------------------------------------------------------------
    flow.append(_paragraph("Method and thresholds", styles["h2"]))
    thresholds = result.thresholds or {}
    threshold_text = " · ".join(
        f"{key.replace('_', ' ')} = {value}" for key, value in thresholds.items()
    )
    flow.append(
        _paragraph(
            "Exact phrases are found with word n-gram fingerprints and verified "
            "token by token against retrieved text. TF-IDF compares sentences "
            "using weighted 1-2 word terms. Semantic similarity is optional and "
            "uses sentence embeddings. Matched text is the union of covered word "
            "characters, with overlaps resolved so no passage is counted twice.",
            styles["body"],
        )
    )
    if threshold_text:
        flow.append(_paragraph(threshold_text, styles["small"], limit=800))
    if result.warnings:
        for warning in result.warnings:
            flow.append(_paragraph(f"Note: {warning}", styles["small"], limit=500))

    flow.append(_paragraph("Limitations", styles["h2"]))
    for item in (
        "Similarity is not proof of plagiarism; correctly cited quotations can match.",
        "Online coverage depends on the configured providers, their indexes, and "
        "which pages robots.txt, paywalls or access controls allow AcadCheck to read.",
        "Search-result snippets are never used as match evidence; only retrieved "
        "full text is compared.",
        "Scanned PDFs are rejected because OCR is not supported.",
        "The tool does not detect AI-generated text, contract cheating or "
        "translated plagiarism.",
    ):
        flow.append(_paragraph(f"• {item}", styles["small"], limit=500))

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title=f"AcadCheck report — {result.submission_title}",
        author="AcadCheck",
        subject="Academic similarity report",
    )
    document.build(flow, onFirstPage=_decorate, onLaterPages=_decorate)
    return buffer.getvalue()
