"""Path 1: run the analysis step by step. Each step: what happens, Run, what came out."""
from __future__ import annotations

import time
from datetime import date

import pandas as pd
import streamlit as st

from gi import backfill, config, engine, extract, ingest, llm, prices, refine, store
from ui import sections
from ui.common import pipeline_strip, setup

setup()
st.title("Analysis, step by step")
pipeline_strip()

ss = st.session_state
ss.setdefault("step", 0)
ss.setdefault("shown", set())

with st.expander("Settings"):
    use_claude = st.toggle("Use Claude for screening and coding", value=llm.available(),
                           disabled=not llm.available(),
                           help="Without Claude, a transparent keyword method is used.")
    st.caption("Claude: " + ("connected" if llm.available() else "not connected — keyword method in use"))
    if st.button("Start over (new corpus)"):
        engine.reset_corpus()
        ss.step, ss.shown = 0, set()
        st.rerun()
METHOD = "llm" if use_claude else "lexicon"


def header(i: int, title: str, what: str):
    st.markdown(f"<p class='step'>Step {i + 1}</p>", unsafe_allow_html=True)
    st.subheader(title)
    st.caption(what)


def run_button(i: int, label: str = "Run") -> bool:
    c1, c2 = st.columns([1, 3])
    go = c1.button(label, key=f"run{i}", type="primary" if ss.step == i else "secondary", width="stretch")
    return go


def done(i: int):
    ss.shown.add(i)
    ss.step = max(ss.step, i + 1)


def instruments():
    p = prices.load()
    return sorted(p["instrument"].unique()) if len(p) else []


# ------------------------------------------------------------------ step 1: collect
header(0, "Collect news and prices",
       "Gather articles about Romania's grain trade, and the market prices to test them against.")
src = st.radio("Source", ["GDELT news index (automatic)", "ProQuest export files", "Synthetic demo"],
               horizontal=True, label_visibility="collapsed")
if src.startswith("GDELT"):
    c1, c2 = st.columns(2)
    a = c1.date_input("From", date(2017, 1, 1), min_value=date(2017, 1, 1))
    b = c2.date_input("To", date.today())
    status = backfill.job_status()
    if status.startswith("running") or status == "starting":
        st.info(f"Collecting in the background — {status.removeprefix('running: ')}. You can leave this page.")
        if st.button("Refresh"):
            st.rerun()
    else:
        if status:
            st.caption(f"Last run: {status[:160]}")
        st.caption("Finds headlines, dates and sources (no full pages). Runs in the background; "
                   "about 1 hour per year of news.")
        if run_button(0, "Collect"):
            if store.count("articles") and not store.count("frontier"):
                engine.reset_corpus()
            backfill.start_job(a.isoformat(), b.isoformat())
            try:
                prices.download_proxies(a.isoformat())
            except Exception as e:  # noqa: BLE001
                st.warning(f"Prices not downloaded ({e}). Import them below.")
            time.sleep(1)
            st.rerun()
        if store.count("frontier") and st.button("Use what has been collected so far"):
            n = backfill.promote_metadata()
            if not store.count("prices"):
                prices.download_proxies(a.isoformat())
            done(0)
            st.rerun()
elif src.startswith("ProQuest"):
    up = st.file_uploader("Export files (TXT, RIS, CSV, XLSX)", accept_multiple_files=True)
    st.caption(f"Or place files in {config.INBOX} and press Import.")
    if run_button(0, "Import"):
        with st.status("Importing") as s:
            for f in up or []:
                (config.INBOX / f.name).write_bytes(f.getvalue())
            r = ingest.import_folder(config.INBOX)
            s.update(label=f"{int(r['articles'].sum()) if len(r) else 0} new articles", state="complete")
            if not store.count("prices"):
                prices.download_proxies()
        done(0)
        st.rerun()
else:
    st.caption("Fictional sources and prices with a known, planted news effect — to check that the method "
               "finds an effect when one exists.")
    if run_button(0, "Generate"):
        from gi import demo
        with st.status("Generating") as s:
            engine.reset_corpus(keep_prices=False)
            info = demo.generate()
            for p in info["files"]:
                ingest.import_file(p.name, p.read_bytes())
            pr = pd.read_csv(info["prices"])
            for inst, g in pr.groupby("instrument"):
                prices.import_prices(g[["date", "close"]].to_csv(index=False).encode(), f"demo_{inst}.csv", inst)
            (config.WORKSPACE / "samples" / ".demo_active").touch()
            s.update(label="Done", state="complete")
        done(0)
        st.rerun()
with st.expander("Prices"):
    p = prices.load()
    if len(p):
        st.caption(", ".join(f"{i}: {g['date'].min():%b %Y}–{g['date'].max():%b %Y}" for i, g in p.groupby("instrument")))
    f = st.file_uploader("Import a price series (CSV/XLSX with date and close)", key="pf")
    inst = st.text_input("Instrument name", "WHEAT")
    if f and st.button("Import prices"):
        prices.import_prices(f.getvalue(), f.name, inst)
        st.rerun()
if 0 in ss.shown or (store.count("articles") and ss.step > 0):
    sections.collect()

if ss.step < 1 and store.count("articles"):
    if st.button("Continue with these articles"):
        done(0)
        st.rerun()
if ss.step < 1:
    st.stop()
st.divider()

# ------------------------------------------------------------------ step 2: clean
header(1, "Clean and remove duplicates",
       "Normalise the text, keep valid dates and languages, and merge copies of the same story.")
if run_button(1):
    with st.status("Cleaning") as s:
        refine.preprocess()
        s.update(label="Finding duplicates")
        refine.deduplicate()
        s.update(label="Done", state="complete")
    done(1)
    st.rerun()
if 1 in ss.shown:
    sections.clean()
if ss.step < 2:
    st.stop()
st.divider()

# ------------------------------------------------------------------ step 3: relevance
header(2, "Keep what is relevant",
       "Decide for each unique story whether it is about Romania's grain sector or trade.")
ok = True
if METHOD == "llm":
    plan = refine.plan_relevance(METHOD)
    est = plan.get("estimate", {})
    st.caption(f"Claude will read about {plan['expected_llm_requests']:,} articles: about "
               f"${est.get('usd_batch', 0):,.2f} (batch) / ${est.get('usd_standard', 0):,.2f} (standard).")
    ok = st.checkbox("I accept this cost, and our licence allows this use of the texts")
if run_button(2) and ok:
    with st.status("Screening") as s:
        refine.screen_relevance(METHOD)
        s.update(label="Done", state="complete")
    done(2)
    st.rerun()
if 2 in ss.shown:
    sections.relevance()
if ss.step < 3:
    st.stop()
st.divider()

# ------------------------------------------------------------------ step 4: coding
header(3, "Code each article",
       "Read the theme, the commodity, and whether the news points to higher or lower prices.")
ids = refine.final_relevant_ids(store.read("relevance"))
ok = True
if METHOD == "llm":
    est = extract.plan_extraction(ids)
    if est.get("requests"):
        st.caption(f"Claude will code {est['requests']:,} articles: about ${est.get('usd_batch', 0):,.2f} (batch) / "
                   f"${est.get('usd_standard', 0):,.2f} (standard).")
        ok = st.checkbox("I accept this cost", key="ok_ex")
if run_button(3) and ok:
    with st.status("Coding") as s:
        extract.run_extraction(ids, METHOD)
        s.update(label="Finding topics")
        extract.run_topics(ids)
        store.log_run("corpus", {"method": METHOD, "relevant": len(ids)})
        s.update(label="Done", state="complete")
    done(3)
    st.rerun()
if 3 in ss.shown:
    sections.coding()
if ss.step < 4:
    st.stop()
st.divider()

# ------------------------------------------------------------------ step 5: sources
header(4, "Score the sources", "Measure how informative each news source is.")
if run_button(4):
    with st.spinner("Scoring"):
        engine.score_sources()
    done(4)
    st.rerun()
if 4 in ss.shown:
    sections.sources()
if ss.step < 5:
    st.stop()
st.divider()

# ------------------------------------------------------------------ step 6: indicators
header(5, "Turn news into weekly numbers", "Add up what each week's news says about prices.")
insts = instruments()
if not insts:
    st.warning("No prices loaded (step 1, Prices).")
    st.stop()
inst = st.radio("Commodity", insts, horizontal=True, key="inst6")
if run_button(5, "Build"):
    done(5)
    st.rerun()
if 5 in ss.shown:
    sections.indicators(inst)
if ss.step < 6:
    st.stop()
st.divider()

# ------------------------------------------------------------------ step 7: evidence
header(6, "Compare news with prices", "Test whether the news signal moves before, with, or after prices.")
if run_button(6, "Test"):
    with st.spinner("Testing"):
        engine.compute_evidence()
    done(6)
    st.rerun()
if 6 in ss.shown:
    sections.evidence(inst)
if ss.step < 7:
    st.stop()
st.divider()

# ------------------------------------------------------------------ step 8: decisions
header(7, "Train the decision models",
       "Learn, from the past only, when to sell, buy, hedge or store — then test on later months.")
if run_button(7, "Train"):
    bar = st.progress(0.0, "Training")
    engine.train_decisions(progress=lambda m, f: bar.progress(min(f, 1.0), m))
    done(7)
    st.rerun()
if 7 in ss.shown:
    sections.decisions()
    st.page_link("ui/results.py", label="See the results and replay the decisions →")
