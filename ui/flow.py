"""The single guided flow: from collected news to a tested decision, one step at a time."""
from __future__ import annotations

import html
from datetime import date

import pandas as pd
import streamlit as st

from gi import backfill, config, engine, extract, llm, prices, refine, store
from ui import sections
from ui.common import setup
from ui.replay_view import view as ask_view

setup()

# ------------------------------------------------------------------ dataset
ss = st.session_state
if "dataset" not in ss:
    config.set_dataset("crawl")
    has_crawl = engine.engine_file().exists()
    ss.dataset = "crawl" if has_crawl else "demo"
config.set_dataset(ss.dataset)

STEPS = [
    ("Collect", "Collect news and prices"),
    ("Clean", "Clean and merge copies"),
    ("Relevant", "Keep what is relevant"),
    ("Understand", "Understand each article"),
    ("Sources", "Score the sources"),
    ("Signal", "Turn news into a weekly signal"),
    ("Compare", "Compare news with prices"),
    ("Learn", "Learn decisions from the past"),
    ("Ask", "Ask the system"),
]
ss.setdefault("i", 0)

top1, top2 = st.columns([3, 2])
top1.markdown("### From grain news to decisions")
pick = top2.selectbox("Data", list(config.DATASETS), index=list(config.DATASETS).index(ss.dataset),
                      format_func=config.DATASETS.get, label_visibility="collapsed")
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


# ------------------------------------------------------------------ building blocks
def flow(inp: str, does: str, out: str):
    """Three boxes: what goes in, what the system does, what comes out."""
    box = ("<div style='flex:1 1 180px;border:1px solid #d9d9d9;border-radius:4px;padding:.55rem .7rem;"
           "background:{bg}'><div style='font-size:.72rem;color:#8a8a8a;text-transform:uppercase;"
           "letter-spacing:.05em'>{h}</div><div style='margin-top:.15rem'>{t}</div></div>")
    arrow = "<div style='align-self:center;color:#8a8a8a;padding:0 .1rem'>→</div>"
    st.markdown(
        "<div style='display:flex;flex-wrap:wrap;gap:.4rem;margin:.4rem 0 1rem 0'>"
        + box.format(bg="#ffffff", h="In", t=inp) + arrow
        + box.format(bg="#f5f5f3", h="The system", t=does) + arrow
        + box.format(bg="#ffffff", h="Out", t=out) + "</div>", unsafe_allow_html=True)


def nav():
    st.divider()
    c1, _, c3 = st.columns([1, 2, 1])
    if i > 0 and c1.button(f"← {STEPS[i - 1][0]}", width="stretch"):
        ss.i -= 1
        st.rerun()
    if i < len(STEPS) - 1 and c3.button(f"{STEPS[i + 1][0]} →", type="primary", width="stretch"):
        ss.i += 1
        st.rerun()


def n(x) -> str:
    return f"{int(x):,}" if pd.notna(x) else "–"


def funnel() -> dict:
    f = store.read("funnel")
    return dict(zip(f["step"], f["n"])) if len(f) else {}


METHOD = "llm" if llm.available() else "lexicon"
st.markdown(f"<p class='step'>Step {i + 1} of {len(STEPS)}</p>", unsafe_allow_html=True)
st.subheader(STEPS[i][1])
fn = funnel()

# ------------------------------------------------------------------ 1 collect
if i == 0:
    a = store.count("articles")
    srcs = store.query("SELECT count(DISTINCT publication) n FROM articles")["n"].iloc[0] if a else 0
    p = prices.load()
    pinfo = ", ".join(sorted(p["instrument"].unique())) if len(p) else "none"
    src_txt = ("GDELT global news index, 2017–2024: headlines about grain and Romania / the Black Sea"
               if ss.dataset == "crawl" else "Synthetic news archive with a planted price effect (test data)")
    flow(src_txt, "Searches the index day by day, keeps each article's headline, date, source and language. "
         "Downloads daily futures prices.", f"<b>{n(a)}</b> articles from <b>{n(srcs)}</b> sources · prices: {pinfo}")
    sections.collect()
    with st.expander("How the engine works here"):
        st.markdown("The search runs once per day of history, so busy days are not cut off by the index's "
                    "limit of 250 results per request. Only public listings are used (headline, link, date, "
                    "source); full pages are not downloaded unless approved. Reuters is searched separately "
                    "and kept as its own source. Prices are CBOT wheat and corn futures, a proxy for "
                    "Romanian export prices.")
    if ss.dataset == "crawl":
        with st.expander("Run / update"):
            status = backfill.job_status()
            st.caption(f"Collection: {status[:200] or 'not started'}")
            c1, c2 = st.columns(2)
            a0 = c1.date_input("From", date(2017, 1, 1))
            b0 = c2.date_input("To", date(2024, 12, 31))
            if not status.startswith("running") and st.button("Collect / continue"):
                backfill.start_job(a0.isoformat(), b0.isoformat())
                st.rerun()
            if store.count("frontier") and st.button("Add everything collected so far to the corpus"):
                backfill.promote_metadata()
                if not store.count("prices"):
                    prices.download_proxies(a0.isoformat())
                st.rerun()

# ------------------------------------------------------------------ 2 clean
elif i == 1:
    dup = 1 - fn.get("after_near_dedup", 0) / max(fn.get("after_preprocessing", 1), 1)
    flow(f"<b>{n(fn.get('collected'))}</b> articles",
         "Cleans the text, drops invalid dates and other languages, then finds copies of the same story "
         "(exact and near-identical) and keeps the earliest.",
         f"<b>{n(fn.get('after_near_dedup'))}</b> unique stories ({dup:.0%} were copies)")
    sections.clean()

# ------------------------------------------------------------------ 3 relevance
elif i == 2:
    flow(f"<b>{n(fn.get('after_near_dedup'))}</b> unique stories",
         "Checks each story: is it about Romania's grain production or trade? Words alone are not enough "
         "('Romania' and 'corn' can appear in a sports story).",
         f"<b>{n(fn.get('relevant'))}</b> relevant stories")
    sections.relevance()

# ------------------------------------------------------------------ 4 understand
elif i == 3:
    flow(f"<b>{n(fn.get('relevant'))}</b> relevant stories",
         "Reads each story: theme, commodity, and whether it points to higher prices (bullish) or lower "
         "(bearish), with a strength from 0 to 3.",
         f"<b>{n(fn.get('extracted'))}</b> coded stories")
    sections.coding()

# ------------------------------------------------------------------ 5 sources
elif i == 4:
    sis = engine.load_sis()
    k = int(sis["table"]["eligible"].sum()) if sis else 0
    flow(f"<b>{n(fn.get('extracted'))}</b> coded stories, grouped by source",
         "Rates every source on relevance, concrete facts, and being first with a story.",
         f"<b>{k}</b> sources ranked; their score becomes their weight in the signal")
    sections.sources()

# ------------------------------------------------------------------ 6 signal
elif i == 5:
    insts = sorted(prices.load()["instrument"].unique()) if store.count("prices") else []
    flow(f"<b>{n(fn.get('extracted'))}</b> coded stories",
         "Adds up each week's stories per commodity: direction × strength × source weight.",
         "one number per week and commodity: the news signal")
    if insts:
        inst = st.radio("Commodity", insts, horizontal=True, key="inst_sig")
        sections.indicators(inst)

# ------------------------------------------------------------------ 7 compare
elif i == 6:
    eng = engine.load_engine() or {}
    insts = eng.get("instruments", [])
    flow("weekly news signal + weekly price changes",
         "Tests whether the signal moves before prices (useful), with them, or after them (no use).",
         "correlations by lag, and price reaction around strong news")
    if insts:
        inst = st.radio("Commodity", insts, horizontal=True, key="inst_cmp")
        sections.evidence(inst)

# ------------------------------------------------------------------ 8 learn
elif i == 7:
    eng = engine.load_engine() or {}
    nd = len(eng.get("decisions", {}))
    flow(f"news signals and prices · <b>{nd}</b> decision × commodity questions",
         "For each question (sell now? hedge? store?), learns from the past only, then answers for the "
         "following months it has not seen, and repeats moving forward in time.",
         "how often it was right, compared with deciding without news")
    sections.decisions()

# ------------------------------------------------------------------ 9 ask
elif i == 8:
    flow("a question, a commodity, and a date in the past",
         "Answers with what it had learned up to the cutoff and the news up to that date only.",
         "its answer, then what really happened — and its record over all dates")
    ask_view()

# ------------------------------------------------------------------ run / update (steps 2-8)
if 1 <= i <= 7:
    with st.expander("Run / update this step"):
        st.caption("Recomputes this step on the current data (" + config.DATASETS[ss.dataset] + "). "
                   "Method: " + ("Claude" if METHOD == "llm" else "keyword baseline (Claude not connected)") + ".")
        ok = True
        if METHOD == "llm" and i in (2, 3):
            est = (refine.plan_relevance(METHOD).get("estimate", {}) if i == 2
                   else extract.plan_extraction(refine.final_relevant_ids(store.read("relevance"))))
            st.caption(f"Estimated Claude cost: ${est.get('usd_batch', 0):,.2f} (batch).")
            ok = st.checkbox("I accept this cost and the licence allows it")
        if st.button("Run", disabled=not ok):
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
                    engine.train_decisions(progress=lambda m, f: s.update(label=m))
                s.update(label="Done", state="complete")
            st.cache_data.clear()
            st.rerun()

nav()
