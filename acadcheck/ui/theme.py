"""Visual theme: white surfaces, dark navy type, restrained blue accents."""

from __future__ import annotations

import html
from typing import Iterable, Sequence

import streamlit as st

__all__ = [
    "badge",
    "info_box",
    "inject",
    "metric_row",
    "page_header",
    "section_label",
    "sidebar_brand",
    "sidebar_footer",
]

CSS = """
<style>
:root {
  --ac-navy: #0b1f3a;
  --ac-navy-soft: #142c4d;
  --ac-blue: #2563eb;
  --ac-blue-soft: #e8efff;
  --ac-ink: #20304a;
  --ac-muted: #5b6b84;
  --ac-line: #dfe6f1;
  --ac-surface: #f6f8fc;
}

html, body, [class*="css"] {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", Roboto, sans-serif;
}

.block-container {
  padding-top: 2.1rem;
  padding-bottom: 3rem;
  max-width: 1120px;
}

h1, h2, h3, h4 { color: var(--ac-navy) !important; letter-spacing: -0.015em; }

/* Sidebar */
section[data-testid="stSidebar"] {
  background-color: var(--ac-navy);
  border-right: 1px solid #142c4d;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
  color: #b9c7db;
}
section[data-testid="stSidebar"] [role="radiogroup"] > label {
  color: #dbe4f2 !important;
  border-radius: 8px;
  padding: 5px 8px;
  margin-bottom: 2px;
  transition: background 0.12s ease;
}
section[data-testid="stSidebar"] [role="radiogroup"] > label:hover {
  background: #17335a;
}
section[data-testid="stSidebar"] hr { border-color: #1d3a63; }

.ac-sidebar-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 4px 0 18px 2px;
}
.ac-mark {
  width: 36px; height: 36px;
  border-radius: 9px;
  background: var(--ac-blue);
  color: #ffffff;
  display: flex; align-items: center; justify-content: center;
  font-weight: 700; font-size: 13px; letter-spacing: 0.04em;
}
.ac-brand-name { color: #ffffff !important; font-weight: 700; font-size: 16px; letter-spacing: -0.01em; }
.ac-brand-tag { color: #8fa3c0 !important; font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.12em; }
.ac-sidebar-stat {
  margin-top: 14px;
  padding: 12px 14px;
  border-radius: 10px;
  background: #10284a;
  border: 1px solid #1d3a63;
  color: #b9c7db;
  font-size: 11.5px;
  line-height: 1.6;
}
.ac-sidebar-stat span { color: #ffffff; font-weight: 700; font-size: 15px; }

/* Page header */
.ac-page-head { margin-bottom: 18px; }
.ac-page-head h1 {
  font-size: 1.85rem !important;
  font-weight: 700 !important;
  margin: 0 0 4px 0 !important;
  color: var(--ac-navy);
}
.ac-page-head p {
  margin: 0;
  color: var(--ac-muted);
  font-size: 0.93rem;
}

/* Metric cards */
.ac-metric {
  background: #ffffff;
  border: 1px solid var(--ac-line);
  border-top: 3px solid var(--ac-blue);
  border-radius: 12px;
  padding: 14px 16px 13px 16px;
  box-shadow: 0 1px 2px rgba(11, 31, 58, 0.04);
  min-height: 96px;
}
.ac-metric-label {
  color: var(--ac-muted);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  font-weight: 600;
}
.ac-metric-value {
  color: var(--ac-navy);
  font-size: 26px;
  font-weight: 700;
  line-height: 1.25;
  margin-top: 4px;
}
.ac-metric-note { color: var(--ac-muted); font-size: 11px; margin-top: 2px; }

/* Section label */
.ac-section-label {
  color: var(--ac-muted);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.11em;
  font-weight: 600;
  margin: 22px 0 8px 0;
}

/* Cards and notes */
.ac-card {
  background: #ffffff;
  border: 1px solid var(--ac-line);
  border-radius: 12px;
  padding: 16px 18px;
}
.ac-note {
  background: var(--ac-surface);
  border: 1px solid var(--ac-line);
  border-left: 3px solid var(--ac-blue);
  border-radius: 8px;
  padding: 11px 14px;
  color: var(--ac-ink);
  font-size: 0.88rem;
  line-height: 1.55;
}
.ac-note.warn { border-left-color: #b7791f; background: #fdf8ee; }
.ac-note.danger { border-left-color: #b42318; background: #fdf1f0; }
.ac-note.ok { border-left-color: #1f7a4d; background: #eff8f2; }

/* Badges */
.ac-badge {
  display: inline-block;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.02em;
  border: 1px solid transparent;
}
.ac-badge.exact { background: #fdecea; color: #9b2318; border-color: #f3c9c4; }
.ac-badge.tfidf { background: #eef4ff; color: #1d4ed8; border-color: #c9d9fb; }
.ac-badge.semantic { background: #f0ecfd; color: #5b3bb8; border-color: #d9cffa; }
.ac-badge.ok { background: #eaf6ef; color: #1c6b45; border-color: #c6e5d3; }
.ac-badge.warn { background: #fdf6e7; color: #8a5a12; border-color: #efdcb3; }
.ac-badge.neutral { background: #eef2f8; color: #3f506a; border-color: #d8e0ec; }

.ac-passage-head {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin: 6px 0 6px 0;
}
.ac-passage-conf { color: var(--ac-ink); font-size: 11.5px; font-weight: 600; }
.ac-passage-src { color: var(--ac-muted); font-size: 11.5px; }

/* Quotes */
.ac-quote {
  background: #ffffff;
  border: 1px solid var(--ac-line);
  border-radius: 8px;
  padding: 11px 13px;
  color: var(--ac-ink);
  font-size: 0.89rem;
  line-height: 1.6;
  white-space: pre-wrap;
}
.ac-quote-label {
  color: var(--ac-muted);
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  font-weight: 600;
  margin-bottom: 5px;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
  border-radius: 8px;
  font-weight: 600;
  border-color: var(--ac-line);
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: var(--ac-blue);
  border-color: var(--ac-blue);
}

/* Inputs */
div[data-baseweb="input"] input, div[data-baseweb="textarea"] textarea {
  border-radius: 8px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
  border: 1px solid var(--ac-line);
  border-radius: 10px;
}

hr { border-color: var(--ac-line); }
</style>
"""

_BRAND = """
<div class="ac-sidebar-brand">
  <div class="ac-mark">AC</div>
  <div>
    <div class="ac-brand-name">AcadCheck</div>
    <div class="ac-brand-tag">Similarity &amp; evidence</div>
  </div>
</div>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.markdown(_BRAND, unsafe_allow_html=True)


def sidebar_footer(source_count: int, check_count: int) -> None:
    st.markdown(
        f'<div class="ac-sidebar-stat"><span>{source_count:,}</span> source '
        f'documents<br/><span>{check_count:,}</span> saved checks</div>',
        unsafe_allow_html=True,
    )
    st.caption("Similarity is evidence, not a verdict.")


def page_header(title: str, subtitle: str = "") -> None:
    subtitle_html = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f'<div class="ac-page-head"><h1>{html.escape(title)}</h1>'
        f"{subtitle_html}</div>",
        unsafe_allow_html=True,
    )


def section_label(text: str) -> None:
    st.markdown(
        f'<div class="ac-section-label">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def metric_row(items: Sequence[tuple[str, str, str]]) -> None:
    columns = st.columns(len(items), gap="medium")
    for column, (label, value, note) in zip(columns, items):
        with column:
            st.markdown(
                f'<div class="ac-metric">'
                f'<div class="ac-metric-label">{html.escape(label)}</div>'
                f'<div class="ac-metric-value">{html.escape(value)}</div>'
                f'<div class="ac-metric-note">{html.escape(note)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


def info_box(text: str, tone: str = "info") -> None:
    tone_class = tone if tone in {"info", "warn", "danger", "ok"} else "info"
    st.markdown(
        f'<div class="ac-note {tone_class}">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def badge(text: str, tone: str = "neutral") -> str:
    tone_class = tone if tone in {"exact", "tfidf", "semantic", "ok", "warn", "neutral"} else "neutral"
    return f'<span class="ac-badge {tone_class}">{html.escape(text)}</span>'
