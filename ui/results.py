"""Path 2: what the analysis found. Replay first, then the evidence behind it."""
from __future__ import annotations

import streamlit as st

from gi import engine, prices
from ui import sections
from ui.common import data_label, pipeline_strip, setup
from ui.replay_view import view as replay_view

setup()
st.title("Results")
st.caption(f"Data: {data_label()}")
pipeline_strip()

eng = engine.load_engine()
if not eng:
    st.info("Nothing to show yet. Run the analysis first.")
    st.page_link("ui/analysis.py", label="Go to the analysis →")
    st.stop()

st.header("Replay: what would the system have advised?", divider="gray")
st.caption("Pick a decision and a training cutoff, then step through the news that came after it. "
           "Only information available at each moment is used.")
replay_view()

st.header("Does the news move with prices?", divider="gray")
insts = eng.get("instruments", [])
inst = st.radio("Commodity", insts, horizontal=True, key="res_inst") if insts else None
if inst:
    sections.indicators(inst)
    sections.evidence(inst)

st.header("Decision models: does news help?", divider="gray")
sections.decisions()

st.header("Which sources are most informative?", divider="gray")
sections.sources()

with st.expander("How the corpus was built"):
    sections.collect()
    sections.clean()
    sections.relevance()
    sections.coding()
