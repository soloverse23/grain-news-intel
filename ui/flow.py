"""The single guided flow: from collected news to a tested decision, one step at a time."""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from gi import backfill, config, engine, extract, llm, prices, refine, store
from ui import sections
from ui.common import setup
from ui.replay_view import view as ask_view

setup()
ss = st.session_state

# ------------------------------------------------------------------ dataset
if "dataset" not in ss:
    config.set_dataset("crawl")
    ss.dataset = "crawl" if engine.engine_file().exists() else "demo"
config.set_dataset(ss.dataset)

# (short name, question the step answers)
STEPS = [
    ("Collect", "What news is there?"),
    ("Clean", "How many different stories?"),
    ("Relevant", "Which stories matter?"),
    ("Understand", "What does each story say?"),
    ("Sources", "Which sources are worth more?"),
    ("Signal", "What did the news say each week?"),
    ("Compare", "Does news move before prices?"),
    ("Learn", "Can it learn good decisions?"),
    ("Ask", "Would it have advised you well?"),
]
ss.setdefault("i", 0)

# ------------------------------------------------------------------ header
h1, h2 = st.columns([5, 2], vertical_alignment="bottom")
h1.markdown("<div class='apptitle'>Grain news → market decisions</div>"
            "<div class='appsub'>Romania's grain trade · does the news help decide?</div>", unsafe_allow_html=True)
pick = h2.selectbox("Data", list(config.DATASETS), index=list(config.DATASETS).index(ss.dataset),
                    format_func=config.DATASETS.get)
if pick != ss.dataset:
    ss.dataset = pick
    st.cache_data.clear()
    st.rerun()

sel = st.segmented_control("Step", list(range(len(STEPS))), default=ss.i, key=f"nav{ss.i}",
                           format_func=lambda k: f"{k + 1} {STEPS[k][0]}", label_visibility="collapsed")
if sel is not None and sel != ss.i:
    ss.i = sel
    st.rerun()
i = ss.i
st.progress((i + 1) / len(STEPS))
st.markdown(f"<div class='stepno'>Step {i + 1} of {len(STEPS)}</div><h2 class='stepq'>{STEPS[i][1]}</h2>",
            unsafe_allow_html=True)


# ------------------------------------------------------------------ building blocks
def flow(a_num: str, a_lab: str, verb: str, b_num: str, b_lab: str):
    """One line: what goes in → what the system does → what comes out."""
    st.markdown(
        f"<div class='flow'><div class='fbox'><div class='fnum'>{a_num}</div><div class='flab'>{a_lab}</div></div>"
        f"<div class='fverb'>{verb}</div>"
        f"<div class='fbox out'><div class='fnum'>{b_num}</div><div class='flab'>{b_lab}</div></div></div>",
        unsafe_allow_html=True)


def n(x) -> str:
    return f"{int(x):,}" if x is not None and pd.notna(x) else "–"


f = store.read("funnel")
fn = dict(zip(f["step"], f["n"])) if len(f) else {}
METHOD = "llm" if llm.available() else "lexicon"

# ------------------------------------------------------------------ steps
if i == 0:
    a = store.count("articles")
    srcs = store.query("SELECT count(DISTINCT publication) n FROM articles")["n"].iloc[0] if a else 0
    crawl = ss.dataset == "crawl"
    flow("2017–2024" if crawl else "test archive", "GDELT news index" if crawl else "synthetic news + prices",
         "search: grain × Romania", n(a), f"articles · {n(srcs)} sources")
    sections.collect()
    with st.expander("Why"):
        st.markdown("The index is searched one day at a time, so busy days are not cut off. Only public "
                    "listings are kept (headline, date, source, link). Prices: CBOT wheat and corn futures, "
                    "a proxy for Romanian export prices." if crawl else
                    "A synthetic archive in which news has a known, delayed effect on prices. It checks that "
                    "the method finds an effect when one exists.")
    if crawl:
        with st.expander("Update"):
            status = backfill.job_status()
            st.caption(f"Collection: {status[:160] or 'not started'}")
            c1, c2 = st.columns(2)
            a0, b0 = c1.date_input("From", date(2017, 1, 1)), c2.date_input("To", date(2024, 12, 31))
            if not status.startswith("running") and st.button("Collect / continue"):
                backfill.start_job(a0.isoformat(), b0.isoformat())
                st.rerun()
            if store.count("frontier") and st.button("Add collected articles"):
                backfill.promote_metadata()
                if not store.count("prices"):
                    prices.download_proxies(a0.isoformat())
                st.rerun()

elif i == 1:
    dup = 1 - fn.get("after_near_dedup", 0) / max(fn.get("after_preprocessing", 1), 1)
    flow(n(fn.get("collected")), "articles", "merge copies", n(fn.get("after_near_dedup")),
         f"stories · {dup:.0%} were copies")
    sections.clean()

elif i == 2:
    flow(n(fn.get("after_near_dedup")), "stories", "keep Romania-grain topics", n(fn.get("relevant")),
         "relevant stories")
    sections.relevance()

elif i == 3:
    d, _ = sections.panels(sections.version())
    up = (d["direction"] == "bullish").mean() if len(d) else 0
    dn = (d["direction"] == "bearish").mean() if len(d) else 0
    flow(n(fn.get("relevant")), "relevant stories", "read: theme · up / down", f"{up:.0%} / {dn:.0%}",
         "point to higher / lower prices")
    sections.coding()

elif i == 4:
    sis = engine.load_sis()
    t = sis["table"] if sis else pd.DataFrame()
    e = t[t["eligible"]].sort_values("SIS", ascending=False) if len(t) else t
    flow(n(len(t)), "sources", "score usefulness", e["source"].iloc[0] if len(e) else "–", "most useful source")
    sections.sources()

elif i == 5:
    insts = sorted(prices.load()["instrument"].unique()) if store.count("prices") else []
    _, pns = sections.panels(sections.version())
    flow(n(fn.get("extracted")), "coded stories", "sum per week", n(len(pns["W"])), "weeks of signal")
    if insts:
        sections.indicators(st.radio("Commodity", insts, horizontal=True, key="inst_sig"))

elif i == 6:
    eng = engine.load_engine() or {}
    insts = eng.get("instruments", [])
    if insts:
        inst = st.radio("Commodity", insts, horizontal=True, key="inst_cmp")
        v = sections.lead_verdict(inst)
        flow("signal", "+ prices", "compare timing", v[0], v[1])
        sections.evidence(inst)

elif i == 7:
    eng = engine.load_engine() or {}
    s = engine.summary_table(eng) if eng.get("decisions") else pd.DataFrame()
    yes = int(((s["q_model"] < 0.05) & (s["diff_model"] > 0)).sum()) if len(s) else 0
    flow(n(len(s)), "decision questions", "learn past → test future", f"{yes} / {len(s)}",
         "where news clearly helps")
    sections.decisions()

elif i == 8:
    ask_view()

# ------------------------------------------------------------------ update (advanced, collapsed)
if 1 <= i <= 7:
    with st.expander("Update"):
        ok = True
        if METHOD == "llm" and i in (2, 3):
            est = (refine.plan_relevance(METHOD).get("estimate", {}) if i == 2
                   else extract.plan_extraction(refine.final_relevant_ids(store.read("relevance"))))
            st.caption(f"Claude cost estimate: ${est.get('usd_batch', 0):,.2f}")
            ok = st.checkbox("Accept cost (and licence allows it)")
        st.caption("Method: " + ("Claude" if METHOD == "llm" else "keyword rules (Claude not connected)"))
        if st.button("Recompute this step", disabled=not ok):
            with st.status("Running") as s:
                if i == 1:
                    refine.preprocess()
                    refine.deduplicate()
                elif i == 2:
                    refine.screen_relevance(METHOD)
                elif i == 3:
                    ids = refine.final_relevant_ids(store.read("relevance"))
                    extract.run_extraction(ids, METHOD)
                    extract.run_topics(ids)
                elif i == 4:
                    engine.score_sources()
                elif i in (5, 6):
                    engine.compute_evidence()
                elif i == 7:
                    engine.train_decisions(progress=lambda m, fr: s.update(label=m))
                s.update(label="Done", state="complete")
            st.cache_data.clear()
            st.rerun()

# ------------------------------------------------------------------ back / next
st.write("")
c1, _, c3 = st.columns([2, 1, 2])
if i > 0 and c1.button(f"← {STEPS[i - 1][0]}", width="stretch"):
    ss.i -= 1
    st.rerun()
if i < len(STEPS) - 1 and c3.button(f"Next: {STEPS[i + 1][0]} →", type="primary", width="stretch"):
    ss.i += 1
    st.rerun()
st.page_link("ui/details.py", label="Detailed tables")
