"""Shared helpers for the interface: small, consistent building blocks."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from gi import charts, engine, store
from gi.config import WORKSPACE

CSS = """<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility: hidden;}
.block-container {padding-top: 1.6rem; max-width: 900px;}
h1, h2, h3, h4, h5 {font-weight: 400;}
.apptitle {font-size: 1.25rem; line-height: 1.2;}
.appsub {color: #8a8a8a; font-size: .85rem;}
.stepno {color: #8a8a8a; font-size: .75rem; letter-spacing: .06em; text-transform: uppercase; margin-top: .6rem;}
h2.stepq {font-size: 1.55rem; margin: .1rem 0 .4rem 0; padding: 0;}
.flow {display: flex; align-items: stretch; gap: .5rem; margin: .4rem 0 1.1rem 0; flex-wrap: wrap;}
.fbox {flex: 1 1 140px; border: 1px solid #d9d9d9; border-radius: 4px; padding: .55rem .8rem;}
.fbox.out {border-color: #1f4e79; background: #f4f7fb;}
.fnum {font-size: 1.45rem; line-height: 1.25;}
.flab {color: #6b6b6b; font-size: .82rem;}
.fverb {flex: 0 1 auto; align-self: center; color: #1f4e79; font-size: .85rem; padding: 0 .2rem;}
.fverb:before {content: "→ "; } .fverb:after {content: " →";}
.take {border-left: 3px solid #1f4e79; padding: .25rem .8rem; margin: .2rem 0 1rem 0; font-size: 1.02rem;}
.step {color: #8a8a8a; font-size: .8rem; letter-spacing: .04em; text-transform: uppercase;}
[data-testid="stMetricValue"] {font-size: 1.3rem;}
@media (max-width: 640px) {
  .block-container {padding: 1rem .8rem 2rem .8rem;}
  h2.stepq {font-size: 1.25rem;}
  .fnum {font-size: 1.2rem;}
  .fverb {flex-basis: 100%; text-align: center;}
  .fverb:before, .fverb:after {content: "";}
  .fverb:before {content: "↓ ";}
}
</style>"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def takeaway(text: str):
    """One plain sentence: what the reader should conclude."""
    st.markdown(f"<div class='take'>{text}</div>", unsafe_allow_html=True)


def how(text: str):
    with st.expander("Why"):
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
    return engine.panels(weighted=False)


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


def flow(a_num: str, a_lab: str, verb: str, b_num: str, b_lab: str):
    """One line: what goes in → what the system does → what comes out."""
    st.markdown(
        f"<div class='flow'><div class='fbox'><div class='fnum'>{a_num}</div><div class='flab'>{a_lab}</div></div>"
        f"<div class='fverb'>{verb}</div>"
        f"<div class='fbox out'><div class='fnum'>{b_num}</div><div class='flab'>{b_lab}</div></div></div>",
        unsafe_allow_html=True)
