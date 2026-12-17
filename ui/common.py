"""Shared helpers for the interface: small, consistent building blocks."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from gi import charts, engine, store
from gi.config import WORKSPACE

CSS = """<style>
#MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
h1 {font-weight: 400; font-size: 1.6rem;} h2, h3, h4, h5 {font-weight: 400;}
[data-testid="stMetricValue"] {font-size: 1.35rem;}
.block-container {padding-top: 3.2rem; max-width: 980px;}
.step {color: #8a8a8a; font-size: 0.8rem; letter-spacing: .04em; text-transform: uppercase; margin-bottom: -.4rem;}
.take {border-left: 3px solid #1f4e79; padding: .2rem .7rem; margin: .3rem 0 1rem 0;}
.ok {color: #2e6b30;} .bad {color: #9e2a2b;}
@media (max-width: 640px) {
  .block-container {padding-left: .8rem; padding-right: .8rem; padding-top: 3.6rem;}
  h1 {font-size: 1.3rem;}
  [data-testid="stMetricValue"] {font-size: 1.1rem;}
}
</style>"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def takeaway(text: str):
    """One plain sentence: what the reader should conclude."""
    st.markdown(f"<div class='take'>{text}</div>", unsafe_allow_html=True)


def how(text: str):
    with st.expander("How the engine works here"):
        st.markdown(text)


def chart(fig, height: int | None = None):
    if height:
        fig.update_layout(height=height)
    fig.update_layout(legend=dict(orientation="h", y=-0.25, x=0))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def table(df: pd.DataFrame, cols: list[str] | None = None, digits: int = 3, height: int | None = None):
    """Key columns first; everything else behind an expander (keeps phones readable)."""
    kw = {"height": height} if height else {}
    show = df[cols] if cols else df
    st.dataframe(show.round(digits), hide_index=True, width="stretch", **kw)
    if cols and len(df.columns) > len(cols):
        with st.expander("All columns"):
            st.dataframe(df.round(digits), hide_index=True, width="stretch")


def version() -> str:
    """Changes whenever stored results change; used as a cache key."""
    parts = [str(store.count(t)) for t in ("articles", "clean", "relevance", "extraction", "prices")]
    for f in (engine.engine_file(), engine.sis_file()):
        parts.append(str(f.stat().st_mtime) if f.exists() else "0")
    return "|".join(parts)


@st.cache_data(show_spinner=False, max_entries=4)
def panels(_v: str):
    return engine.panels()


def data_label() -> str:
    from gi.config import dataset
    if dataset() == "demo":
        return "synthetic demonstration data"
    ch = store.query("SELECT channel, count(*) n FROM articles GROUP BY 1") if store.count("articles") else None
    if ch is None or ch.empty:
        return "no data yet"
    names = {"gdelt_meta": "GDELT headlines", "crawl": "crawled full text", "export": "ProQuest exports",
             "manual": "manual input"}
    return ", ".join(f"{names.get(c, c)} ({n:,})" for c, n in zip(ch["channel"], ch["n"]))


def pipeline_strip():
    """Where the data is now: one compact line of stage counts."""
    f = store.read("funnel")
    n = dict(zip(f["step"], f["n"])) if len(f) else {}
    eng = engine.load_engine() or {}
    items = [("Collected", n.get("collected")), ("Unique", n.get("after_near_dedup")),
             ("Relevant", n.get("relevant")), ("Coded", n.get("extracted")),
             ("Sources scored", "yes" if engine.sis_file().exists() else None),
             ("Evidence", "yes" if eng.get("evidence") else None),
             ("Models", len(eng.get("decisions", {})) or None)]
    parts = []
    for k, v in items:
        val = "–" if v is None else (f"{v:,}" if isinstance(v, int) else v)
        style = "" if v is not None else " style='color:#b0b0b0'"
        parts.append(f"<span{style}>{k}&nbsp;<b>{val}</b></span>")
    st.markdown("<div style='line-height:1.9'>" + " &rarr; ".join(parts) + "</div>", unsafe_allow_html=True)


__all__ = ["setup", "takeaway", "how", "chart", "table", "version", "panels", "data_label",
           "pipeline_strip", "charts"]
