"""Grain news market intelligence: research prototype interface."""
import streamlit as st

st.set_page_config(page_title="Grain News Market Intelligence", layout="centered",
                   initial_sidebar_state="collapsed")
nav = st.navigation([
    st.Page("ui/flow.py", title="Analysis", default=True),
    st.Page("ui/details.py", title="Details"),
], position="hidden")
nav.run()
