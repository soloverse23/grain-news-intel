"""Home: the two paths."""
import streamlit as st

from ui.common import data_label, pipeline_strip, setup

setup()
st.title("From grain news to market intelligence")
st.caption("Romania's grain trade: does the news tell us something about prices, and which decisions can it support?")

c1, c2 = st.columns(2)
with c1:
    st.markdown("#### 1 · Analysis")
    st.caption("Collect the news, then run each step yourself and see what it does.")
    st.page_link("ui/analysis.py", label="Start →")
with c2:
    st.markdown("#### 2 · Results")
    st.caption("What the analysis found: replay of decisions, links between news and prices, sources.")
    st.page_link("ui/results.py", label="Open →")

st.divider()
st.caption(f"Current data: {data_label()}")
pipeline_strip()
