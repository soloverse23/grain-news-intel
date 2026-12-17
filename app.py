"""Grain news market intelligence: research prototype interface."""
import streamlit as st

st.set_page_config(page_title="Grain News Market Intelligence", layout="centered",
                   initial_sidebar_state="collapsed")
nav = st.navigation([
    st.Page("ui/home.py", title="Home", default=True),
    st.Page("ui/analysis.py", title="Analysis"),
    st.Page("ui/results.py", title="Results"),
    st.Page("ui/details.py", title="Details"),
], position="top")
nav.run()
