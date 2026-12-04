"""AcadCheck — Streamlit entry point.

Run with:
    .venv/bin/streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="AcadCheck",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

from acadcheck.ui.pages import render  # noqa: E402  (after set_page_config)

render()
