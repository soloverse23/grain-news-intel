"""Grain News Market Intelligence: research prototype interface."""
from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from gi import (analysis, charts, config, crawler, decision, engine, ingest, llm, prices, refine,
                report, store, validation)
from gi.decisions import Decision, delete_custom, load_all, save_custom
from gi.indicators import FREQ, gni
from gi.sources import LABELS

st.set_page_config(page_title="Grain News Market Intelligence", layout="wide")
st.markdown("""<style>
#MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
h1 {font-weight: 400; font-size: 1.7rem;} h2, h3 {font-weight: 400;}
[data-testid="stMetricValue"] {font-size: 1.4rem;}
.block-container {padding-top: 2rem; max-width: 1150px;}
</style>""", unsafe_allow_html=True)

PAGES = ["Overview", "1  Data collection", "2  Refinement", "3  Extraction", "4  Source evaluation",
         "5  Indicators", "6  Market evidence", "7  Decision models", "8  New articles",
         "9  Validation", "Reports", "Settings"]
page = st.sidebar.radio("Stage", PAGES, label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption(f"Claude: {'connected' if llm.available() else 'not connected (lexicon baseline)'}")
if (config.WORKSPACE / "samples" / ".demo_active").exists():
    st.sidebar.caption("Data: synthetic demonstration set")


def method(text: str):
    with st.expander("Method"):
        st.markdown(text)


def need(*tables) -> bool:
    missing = [t for t in tables if not store.exists(t)]
    if missing:
        st.info("Run the previous stage first.")
        return False
    return True


def table(df: pd.DataFrame, height: int | None = None, digits: int = 3):
    kw = {"height": height} if height else {}
    st.dataframe(df.round(digits) if hasattr(df, "round") else df, hide_index=True, width="stretch", **kw)


def method_choice(key: str) -> str:
    opts = ["Claude (structured output)", "Lexicon baseline"]
    c = st.radio("Method", opts, index=0 if llm.available() else 1, horizontal=True, key=key)
    if c.startswith("Claude") and not llm.available():
        st.warning("Claude is not connected (see Settings). The lexicon baseline will be used.")
        return "lexicon"
    return "llm" if c.startswith("Claude") else "lexicon"


def add_articles(df: pd.DataFrame, replace: bool):
    if replace:
        store.drop("articles")
        store.reset_downstream("articles")
    store.upsert(df, "articles")
    return store.count("articles")


# ============================================================================ Overview
if page == "Overview":
    st.title("From grain news to market intelligence")
    st.markdown("Research prototype implementing the methodology of the study: unstructured news on "
                "Romania's grain sector is refined, coded and quantified, news sources are evaluated, "
                "and the resulting indicators are tested against market prices and trader decisions.")
    f = store.read("funnel")
    sis, eng = engine.load_sis(), engine.load_engine()
    rows = [
        ("1  Data collection", "Exported files (ProQuest) and topic-driven crawling", len(store.read("articles"))),
        ("2  Refinement", "Preprocessing, deduplication, relevance screening",
         int(f.loc[f["step"] == "relevant", "n"].iloc[0]) if not f.empty and (f["step"] == "relevant").any() else 0),
        ("3  Extraction", "Entities, events, categories, market impact, topics", len(store.read("extraction"))),
        ("4  Source evaluation", "Source Intelligence Score with sensitivity analysis",
         0 if sis is None else int(sis["table"]["eligible"].sum())),
        ("5  Indicators", "GNI, Market Signal Index, Risk Index", len(store.read("extraction"))),
        ("6  Market evidence", "Lead-lag, event study, Granger, volatility", 0 if eng is None else len(eng["instruments"])),
        ("7  Decision models", "One model per decision and instrument, walk-forward", 0 if eng is None else len(eng["decisions"])),
        ("8  New articles", "Apply trained models to new exports or crawls", None),
        ("9  Validation", "Agreement with human annotation", None),
    ]
    table(pd.DataFrame(rows, columns=["stage", "content", "items"]))
    st.caption("Items: articles, relevant articles, ranked sources, instruments or trained models.")
    st.markdown("##### Demonstration data")
    st.caption("Loads a synthetic corpus (ProQuest export format, fictional sources) and synthetic prices "
               "with a planted news effect (positive control). It exercises every stage; results have no "
               "empirical meaning.")
    eff = st.slider("Planted effect size (log-price per intensity unit)", 0.0, 0.05, 0.03, 0.005)
    if st.button("Load demonstration data and run all stages"):
        from gi import demo
        with st.status("Running") as s:
            info = demo.generate(effect_size=eff)
            arts = pd.concat([ingest.load_file(p.name, p.read_bytes()) for p in info["files"]])
            add_articles(arts, replace=True)
            store.drop("prices")
            p = pd.read_csv(info["prices"])
            for inst, g in p.groupby("instrument"):
                prices.import_prices(g[["date", "close"]].to_csv(index=False).encode(), f"demo_{inst}.csv", inst)
            s.update(label="Refinement and extraction")
            engine.run_corpus("lexicon")
            s.update(label="Training decision models")
            engine.train_engine()
            (config.WORKSPACE / "samples" / ".demo_active").touch()
            s.update(label="Done", state="complete")
        st.rerun()

# ============================================================================ 1 Data
elif page == "1  Data collection":
    st.title("Data collection")
    method("Two input channels share one article schema (publication, date, title, full text, URL, "
           "document id, detected originating agency).\n\n"
           "- **Exported files**: ProQuest *Text only* exports (.txt), RIS, CSV/XLSX and HTML.\n"
           "- **Topic crawl**: a topic is expanded into search queries (Claude if connected), candidate "
           "articles are discovered through the GDELT DOC 2.0 index (rolling three-month window) and "
           "optional RSS feeds, and full text is fetched only where robots.txt permits.")
    t1, t2, t3 = st.tabs(["Exported files", "Topic crawl", "Prices"])
    with t1:
        files = st.file_uploader("Export files", accept_multiple_files=True,
                                 type=["txt", "ris", "csv", "xlsx", "xls", "html", "htm"])
        replace = st.checkbox("Replace current corpus", value=False)
        if files and st.button("Import"):
            df = pd.concat([ingest.load_file(f.name, f.getvalue()) for f in files])
            n = add_articles(df, replace)
            (config.WORKSPACE / "samples" / ".demo_active").unlink(missing_ok=True)
            st.success(f"{len(df)} articles parsed; corpus now {n} articles.")
    with t2:
        topic = st.text_input("Topic", "Romania wheat exports through Constanta and Danube ports")
        c1, c2 = st.columns(2)
        days = c1.number_input("Days back (max 90)", 7, 90, 30)
        per_q = c2.number_input("Articles per query", 10, 250, 50)
        feeds = st.text_area("RSS feeds (optional, one per line)", "")
        add = st.checkbox("Add results to corpus", value=True)
        if st.button("Run crawl"):
            with st.status("Crawling") as s:
                df, meta = crawler.crawl(topic, days, per_q, [x for x in feeds.splitlines() if x.strip()],
                                         progress=lambda m: s.update(label=m))
                s.update(label="Done", state="complete")
            st.json(meta)
            table(df[["date", "publication", "title", "url"]], 300)
            if add and len(df):
                st.success(f"Corpus now {add_articles(df, False)} articles.")
    with t3:
        st.caption("Daily closes per instrument (columns: date, close). Recommended: Euronext/MATIF "
                   "settlement prices for milling wheat, corn and rapeseed.")
        c1, c2 = st.columns([2, 1])
        up = c1.file_uploader("Price file", type=["csv", "xlsx"])
        inst = c2.selectbox("Instrument", ["WHEAT", "CORN", "RAPESEED"])
        if up and st.button("Import prices"):
            prices.import_prices(up.getvalue(), up.name, inst)
            st.success("Imported.")
        if st.button("Download CBOT wheat and corn (proxy)"):
            try:
                prices.download_proxies()
                st.success("Downloaded.")
            except Exception as e:
                st.error(f"Download failed: {e}")
        p = prices.load()
        if not p.empty:
            table(p.groupby(["instrument", "source"]).agg(first=("date", "min"), last=("date", "max"),
                                                          days=("close", "size")).reset_index())
    a = store.read("articles")
    if not a.empty:
        st.markdown("##### Corpus")
        c1, c2, c3 = st.columns(3)
        c1.metric("Articles", len(a)); c2.metric("Sources", a["publication"].nunique())
        c3.metric("Period", f"{a['date'].min()} to {a['date'].max()}")
        table(a.groupby(["channel", "publication"]).size().rename("articles").reset_index()
              .sort_values("articles", ascending=False), 300)

# ============================================================================ 2 Refinement
elif page == "2  Refinement":
    st.title("Refinement")
    method("1. **Preprocessing**: HTML and boilerplate removal, normalised source names and dates, "
           "restriction to the study window and English.\n"
           "2. **Exact duplicates**: identical normalised text (hash).\n"
           "3. **Near duplicates**: TF-IDF (word 1-2 grams) cosine similarity ≥ threshold between articles "
           "published within 7 days, linked by union-find; the earliest article of each cluster is canonical. "
           "Cluster membership is kept for source evaluation.\n"
           "4. **Relevance screening** of canonical articles against predefined criteria; output: relevant / "
           "not relevant / ambiguous, confidence, link type and a one-sentence reason. Ambiguous cases are "
           "decided manually below.")
    if not need("articles"):
        st.stop()
    c1, c2 = st.columns([2, 1])
    with c1:
        m = method_choice("ref_m")
    thr = c2.slider("Near-duplicate threshold", 0.6, 0.95, 0.8, 0.05)
    if st.button("Run refinement and extraction"):
        bar = st.progress(0.0)
        engine.run_corpus(m, thr, progress=lambda i, n: bar.progress(i / n))
        st.rerun()
    if not store.exists("funnel"):
        st.stop()
    st.plotly_chart(charts.funnel(store.read("funnel")), width="stretch")
    t1, t2, t3 = st.tabs(["Relevance decisions", "Ambiguous: manual review", "Duplicate clusters"])
    rel, clean, dd = store.read("relevance"), store.read("clean"), store.read("dedup")
    with t1:
        r = rel.merge(clean[["id", "date", "publication", "title"]], on="id")
        lab = st.multiselect("Label", ["relevant", "not_relevant", "ambiguous"], ["relevant", "not_relevant"])
        table(r[r["label"].isin(lab)][["date", "publication", "title", "label", "confidence", "link_type", "reason"]], 420)
    with t2:
        amb = rel[rel["label"] == "ambiguous"].merge(clean[["id", "title", "body"]], on="id")
        if amb.empty:
            st.caption("No ambiguous articles.")
        else:
            amb["manual_label"] = amb["manual_label"].replace("", None)
            ed = st.data_editor(amb[["id", "title", "reason", "manual_label"]], hide_index=True,
                                width="stretch", disabled=["id", "title", "reason"],
                                column_config={"manual_label": st.column_config.SelectboxColumn(
                                    options=["relevant", "not_relevant"])})
            if st.button("Save decisions and re-run extraction"):
                upd = dict(zip(ed["id"], ed["manual_label"].fillna("")))
                rel["manual_label"] = [upd.get(i, v) for i, v in zip(rel["id"], rel["manual_label"])]
                store.write(rel, "relevance")
                engine.continue_after_review(m)
                st.rerun()
    with t3:
        multi = dd[dd["cluster_size"] > 1].sort_values("cluster_size", ascending=False)
        st.caption(f"{multi['cluster'].nunique()} clusters with more than one article.")
        if len(multi):
            cl = st.selectbox("Cluster", multi["cluster"].unique())
            x = multi[multi["cluster"] == cl].merge(clean[["id", "title"]], on="id")
            table(x[["date", "publication", "title", "is_canonical", "dup_type", "similarity"]])

# ============================================================================ 3 Extraction
elif page == "3  Extraction":
    st.title("Information extraction")
    method("One structured-output call per relevant article performs, against a fixed JSON schema: "
           "named-entity recognition (countries, commodities, companies, ports and routes, institutions, "
           "quantities), event extraction (typed events with commodity and location), multi-label "
           "classification into six categories, grain origin (Romanian vs. Ukrainian transit) and market "
           "impact (direction, intensity 0-3, rationale). The lexicon baseline produces the same schema "
           "from keyword rules and serves as a comparison method.\n\n"
           "Specificity of an article = 1 − exp(−(entities + 2·quantities + 2·events)/12).\n\n"
           "Topics: BERTopic if installed, otherwise NMF on TF-IDF of lemmatised text.")
    if not need("extraction"):
        st.stop()
    ex, clean = store.read("extraction"), store.read("clean")
    d = ex.merge(clean[["id", "date", "publication", "title"]], on="id")
    st.caption(f"{len(d)} articles, method: {d['method'].iloc[0]}.")
    t1, t2, t3 = st.tabs(["Article", "Distributions", "Topics"])
    with t1:
        sel = st.selectbox("Article", d.sort_values("date")["title"] + "  |  " + d.sort_values("date")["date"])
        r = d[(d["title"] + "  |  " + d["date"]) == sel].iloc[0]
        c1, c2 = st.columns([1, 1])
        c1.markdown(f"**{r['publication']}**, {r['date']}")
        c1.write(clean.set_index("id").loc[r["id"], "body"][:3000])
        c2.json(json.loads(r["json"]), expanded=2)
    with t2:
        c1, c2 = st.columns(2)
        cats = d["categories"].str.split(";").explode().value_counts()
        c1.plotly_chart(charts.bars(cats.index, cats.values, "Categories (multi-label)", "articles"), width="stretch")
        ev = d["event_types"].str.split(";").explode().replace("", None).dropna().value_counts()
        c2.plotly_chart(charts.bars(ev.index, ev.values, "Event types", "events", horizontal=True), width="stretch")
        table(pd.crosstab(d["primary_category"], d["direction"]).reset_index())
        table(d["grain_origin"].value_counts().rename_axis("grain origin").reset_index())
    with t3:
        tp = store.read("topics")
        if not tp.empty:
            st.caption(f"Method: {tp['method'].iloc[0]}")
            table(tp.groupby(["topic", "topic_label"]).size().rename("articles").reset_index()
                  .sort_values("articles", ascending=False))

# ============================================================================ 4 Sources
elif page == "4  Source evaluation":
    st.title("Source evaluation")
    method("Per source *s*:\n\n"
           "- **R** relevance: share of its articles that are relevant.\n"
           "- **P** specificity: mean specificity of its relevant articles.\n"
           "- **U** non-redundancy: share of its relevant articles that are the original (earliest) version "
           "of their story.\n"
           "- Extended, optional: **T** timeliness (share of multi-source stories it reported first) and "
           "**M** market alignment (hit rate of its directional signals against the 5-day price change).\n\n"
           "Small samples are shrunk towards the corpus value: x̃ = (n·x̄ + a·x₀)/(n + a). Criteria are "
           "min-max normalised across sources with at least the minimum number of relevant articles. "
           "SIS = Σ wₖ·x̃ₖ. Robustness: rankings under 2,000 random weight vectors w ~ Dirichlet(1,…,1), "
           "summarised by Kendall's τ, and leave-one-criterion-out rankings. Volume is reported separately.")
    if not need("extraction"):
        st.stop()
    c1, c2, c3, c4 = st.columns(4)
    wR, wP, wU = c1.slider("w Relevance", 0.0, 1.0, 1 / 3), c2.slider("w Specificity", 0.0, 1.0, 1 / 3), c3.slider("w Non-redundancy", 0.0, 1.0, 1 / 3)
    ext = c4.checkbox("Include extended criteria", False)
    minn = c4.number_input("Min. relevant articles", 1, 50, 5)
    w = {"R": wR, "P": wP, "U": wU}
    if ext:
        c1, c2 = st.columns(2)
        w["T"], w["M"] = c1.slider("w Timeliness", 0.0, 1.0, 0.2), c2.slider("w Market alignment", 0.0, 1.0, 0.2)
    res = engine.score_sources(w, ext, int(minn))
    tb, crit = res["table"], res["criteria"]
    show = ["source", "articles", "relevant_articles"] + [f"raw_{c}" for c in crit] + crit + ["SIS", "rank"]
    table(tb[[c for c in show if c in tb.columns]].rename(
        columns={**{f"raw_{c}": f"{LABELS[c]} (raw)" for c in crit}, **{c: f"{LABELS[c]} (adj.)" for c in crit}}))
    st.plotly_chart(charts.criteria(tb, crit, LABELS), width="stretch")
    s = st.selectbox("Explanation for", tb["source"])
    st.write(tb.set_index("source").loc[s, "explanation"])
    st.markdown("##### Sensitivity")
    if res["sensitivity_stats"]:
        ss = res["sensitivity_stats"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Kendall τ", f"{ss['mean_kendall_tau']:.2f}")
        c2.metric("5th percentile τ", f"{ss['p05_kendall_tau']:.2f}")
        c3.metric("Draws", ss["draws"])
        table(res["sensitivity"])
        table(pd.DataFrame([{"ranking without": LABELS[k.split('_')[1]], "Kendall τ vs. baseline": v}
                            for k, v in ss.items() if k.startswith("without_")]))

# ============================================================================ 5 Indicators
elif page == "5  Indicators":
    st.title("Indicators")
    method("GNI(c,t) = N(c,t) / N(t): share of unique relevant articles in category c during period t.\n\n"
           "MSI(k,w) = Σ dᵢ·Iᵢ·w_s(i): Market Signal Index for instrument k in week w, with direction "
           "d ∈ {−1, 0, 1}, intensity I ∈ {0,…,3} and source weight w_s = 0.5 + SIS.\n\n"
           "RI(w) = Σ Iᵢ·1[risk]: Risk Index, direction-free.")
    if not need("extraction"):
        st.stop()
    d, panel = engine.frames()
    fq = st.radio("Frequency", list(FREQ), index=1, horizontal=True)
    g = gni(d, FREQ[fq])
    st.plotly_chart(charts.lines(g, list(config.CATEGORIES), ytitle="share of articles",
                                 names=config.CATEGORIES), width="stretch")
    table(g.reset_index(), 250)
    msi = [c for c in panel.columns if c.startswith("MSI_") and c != "MSI_all"]
    st.plotly_chart(charts.lines(panel.rolling(4).mean(), msi + ["RI"], "Weekly MSI and RI (4-week mean)"),
                    width="stretch")

# ============================================================================ 6 Evidence
elif page == "6  Market evidence":
    st.title("Market evidence")
    method("- **Lead-lag**: corr(MSI_w, r_{w+k}) for k = −4,…,4 weeks. k > 0: news precedes price changes "
           "(predictive content); k < 0: prices move before the news.\n"
           "- **Event study**: abnormal daily returns around publication of articles with intensity ≥ 2, "
           "constant-mean model estimated on days [−60, −11]; window tests before, at and after publication.\n"
           "- **Granger causality**: F-tests for MSI → returns and returns → MSI, lags 1-4.\n"
           "- **Risk and volatility**: Spearman correlation between RI_w and realised volatility in weeks "
           "w+1,…,w+4.")
    eng = engine.load_engine()
    if st.button("Train / re-train knowledge engine"):
        with st.status("Training") as s:
            engine.train_engine(progress=lambda m: s.update(label=m))
            s.update(label="Done", state="complete")
        st.rerun()
    if eng is None:
        st.info("Load prices and train the engine.")
        st.stop()
    inst = st.radio("Instrument", eng["instruments"], horizontal=True)
    e = eng["evidence"][inst]
    c1, c2 = st.columns(2)
    c1.markdown("##### Lead-lag correlation")
    c1.plotly_chart(charts.lead_lag(e["lead_lag"]), width="stretch")
    c2.markdown("##### Event study (all instruments)")
    c2.plotly_chart(charts.event_path(eng["event_study"]["path"]), width="stretch")
    table(eng["event_study"]["tests"], digits=4)
    c1, c2 = st.columns(2)
    c1.markdown("##### Granger causality")
    c1.dataframe(e["granger"].round(4), hide_index=True, width="stretch")
    c2.markdown("##### Risk Index and subsequent volatility")
    if e["risk_vol"]:
        rv = e["risk_vol"]
        c2.write(f"Spearman ρ = {rv['spearman_rho']:.3f} (p = {rv['p_value']:.3f}, n = {rv['n_weeks']} weeks). "
                 f"Mean subsequent volatility: {rv['fwd_vol_high_risk_weeks']:.1%} in high-risk weeks "
                 f"(top quintile of RI) vs. {rv['fwd_vol_low_risk_weeks']:.1%} in low-risk weeks.")

# ============================================================================ 7 Decisions
elif page == "7  Decision models":
    st.title("Decision models")
    method("Each decision is a binary question linked to an observable market outcome over a horizon "
           "(label = 1 if the condition holds). Features at the end of week w: instrument MSI (lags 0-2), "
           "MSI of all news, RI, GNI shares, article count, last return, 4-week momentum and volatility.\n\n"
           "Purged expanding-window walk-forward: 52 initial weeks, refit every 4 weeks, the last h weeks "
           "before each test block removed from training. All metrics are out-of-sample.\n\n"
           "News-based methods (logistic regression, parsimonious logistic, gradient boosting, news rule) "
           "are compared with no-news baselines (majority class, momentum, price-only model under the same "
           "protocol). Economic value: mean realised outcome when the model recommends the action vs. when "
           "it does not (Welch t-test). Confidence intervals: moving-block bootstrap (block 4 weeks).")
    decs = load_all()
    table(pd.DataFrame([{"decision": d.name, "question": d.question, "label = 1 if": d.describe_label(),
                         "action if 1": d.action_if_true, "action if 0": d.action_if_false,
                         "type": "custom" if d.custom else "core"} for d in decs]))
    with st.expander("Add a decision"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Name")
        q = c2.text_input("Question")
        c1, c2, c3, c4 = st.columns(4)
        oc = c1.selectbox("Outcome", ["return", "volatility"])
        op = c2.selectbox("Condition", [">", "<"])
        th = c3.number_input("Threshold (% or percentile)", value=0.0)
        hz = c4.number_input("Horizon (periods)", 1, 60, 4)
        fq = c4.radio("Frequency", ["W", "D"], horizontal=True, format_func=lambda f: "weekly" if f == "W" else "daily")
        c1, c2 = st.columns(2)
        a1, a0 = c1.text_input("Action if condition holds"), c2.text_input("Action otherwise")
        if st.button("Save decision") and name and a1 and a0:
            key = "custom_" + "".join(ch for ch in name.lower() if ch.isalnum())[:20]
            save_custom(Decision(key, name, q or name, "Custom", oc, op, th, int(hz), a1, a0, "User-defined.", freq=fq))
            st.success("Saved. Re-train the engine to include it.")
        cust = [d for d in decs if d.custom]
        if cust:
            dk = st.selectbox("Delete custom decision", [d.key for d in cust])
            if st.button("Delete"):
                delete_custom(dk); st.rerun()
    if st.button("Train / re-train knowledge engine"):
        with st.status("Training") as s:
            engine.train_engine(progress=lambda m: s.update(label=m))
            s.update(label="Done", state="complete")
        st.rerun()
    eng = engine.load_engine()
    if eng is None:
        st.stop()
    st.markdown("##### Summary (out-of-sample)")
    stt = engine.summary_table(eng)
    stt["bal_acc_95ci"] = stt["bal_acc_95ci"].map(lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]")
    table(stt)
    st.markdown("##### Detail")
    names = {d.key: d for d in decs}
    keys = [k for k in eng["decisions"]]
    sel = st.selectbox("Decision / instrument", keys, format_func=lambda k: f"{names[k[0]].name if k[0] in names else k[0]} / {k[1]}")
    it = eng["decisions"][sel]
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected model", it["best_model"])
    ci = it["ci"]
    c2.metric("Balanced accuracy 95% CI", f"[{ci['bal_acc_ci'][0]:.2f}, {ci['bal_acc_ci'][1]:.2f}]" if ci else "n/a")
    c3.metric("AUC 95% CI", f"[{ci['auc_ci'][0]:.2f}, {ci['auc_ci'][1]:.2f}]" if ci.get("auc_ci") else "n/a")
    table(it["metrics"].drop(columns=["welch_t"]))
    c1, c2 = st.columns(2)
    c1.markdown("Calibration")
    c1.plotly_chart(charts.calibration(it["calibration"]), width="stretch")
    if it.get("importance") is not None:
        c2.markdown("Standardised logistic coefficients")
        imp = it["importance"].head(10)
        c2.plotly_chart(charts.bars(imp["feature"], imp["std_coefficient"], horizontal=True, height=300),
                        width="stretch")
    if it.get("simulation"):
        s = it["simulation"]
        st.write(f"Illustrative simulation: average price with model timing {s['avg_price_timed']:.3f} vs. "
                 f"{s['avg_price_uniform']:.3f} with uniform timing (index units), "
                 f"difference {s['improvement_pct']:+.2f}% in the trader's favour. No transaction costs.")

# ============================================================================ 8 New articles
elif page == "8  New articles":
    st.title("New articles")
    method("The new batch passes through the same cleaning, relevance screening and extraction as the "
           "historical corpus, without being added to it. Its signals are appended to the latest week and "
           "every trained decision model returns P(condition). Confidence is empirical: among the model's "
           "past out-of-sample predictions with a similar probability (±0.10, same side of 0.5), the share "
           "that was correct, with a Wilson 95% interval, shown next to the base rate of the same answer.")
    eng = engine.load_engine()
    if eng is None or not store.exists("extraction"):
        st.info("Train the knowledge engine first.")
        st.stop()
    src = st.radio("Input", ["Exported file", "Topic crawl", "Paste text"], horizontal=True)
    raw = None
    if src == "Exported file":
        f = st.file_uploader("File", type=["txt", "ris", "csv", "xlsx", "html"])
        if f:
            raw = ingest.load_file(f.name, f.getvalue(), "new")
    elif src == "Topic crawl":
        topic = st.text_input("Topic", "Romania grain exports Black Sea")
        if st.button("Crawl"):
            with st.spinner("Crawling"):
                raw, _ = crawler.crawl(topic, 14, 40)
            st.session_state["crawl_new"] = raw
        raw = st.session_state.get("crawl_new")
    else:
        c1, c2 = st.columns([3, 1])
        title = c1.text_input("Title")
        pub = c2.text_input("Source", "Manual input")
        body = st.text_area("Text", height=160)
        if title and body:
            raw = ingest._finish([{"title": title, "body": body, "publication": pub,
                                   "date": pd.Timestamp.today().date().isoformat()}], "new", "manual")
    if raw is not None and len(raw) and st.button(f"Analyse {len(raw)} article(s)"):
        with st.spinner("Processing"):
            b = decision.process_batch(raw, "auto")
            r = decision.recommend(b, engine.frames()[0], prices.load(), engine.source_weights(), eng)
        st.caption(f"{r['n_relevant']} of {r['n_batch']} articles relevant.")
        rec = r["recommendations"]
        if len(rec):
            rec["hit_rate_95ci"] = rec["hit_rate_95ci"].map(lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]")
            table(rec[["decision", "instrument", "p_condition", "recommendation", "historical_hit_rate",
                       "hit_rate_95ci", "base_rate_of_answer", "similar_past_predictions", "label_definition"]])
            st.caption("Hit rate above the base rate of the same answer indicates information beyond "
                       "always giving the usual answer.")
        if len(r["drivers"]):
            st.markdown("##### Articles with the largest weighted signal")
            table(r["drivers"])
        with st.expander("Coded articles"):
            table(b[["date", "publication", "title", "relevance", "primary_category", "direction", "intensity", "summary"]])
        st.caption("Research prototype. Outputs are model estimates with the stated historical reliability, "
                   "not trading advice.")

# ============================================================================ 9 Validation
elif page == "9  Validation":
    st.title("Validation")
    method("A stratified sample is annotated blind (machine labels hidden). Reported: relevance "
           "precision, recall and F1 (two policies for ambiguous cases); per-category precision, recall and "
           "F1 with micro and macro averages; direction accuracy and Cohen's κ; origin accuracy; duplicate "
           "detection precision and recall on a pair sample containing machine-linked pairs and "
           "high-similarity unlinked pairs. Source ranking: Spearman correlation with an expert ranking.")
    if not need("relevance"):
        st.stop()
    c1, c2 = st.columns(2)
    n = c1.number_input("Articles to annotate", 50, 400, 150)
    npairs = c2.number_input("Duplicate pairs", 20, 200, 60)
    st.download_button("Download annotation workbook",
                       validation.annotation_workbook(store.read("clean"), store.read("dedup"),
                                                      store.read("relevance"), int(n), int(npairs)),
                       "annotation_workbook.xlsx")
    up = st.file_uploader("Completed workbook", type=["xlsx"])
    if up:
        r = validation.evaluate(up.getvalue(), store.read("relevance"), store.read("extraction"))
        st.write(f"Annotated articles: {r['n_annotated']}")
        table(pd.DataFrame(r.get("relevance", [])))
        if "categories" in r:
            table(r["categories"])
            st.write(f"Category F1: micro {r['category_micro_f1']:.3f}, macro {r['category_macro_f1']:.3f}")
        if "direction_accuracy" in r:
            st.write(f"Direction: accuracy {r['direction_accuracy']:.3f}, Cohen's κ {r['direction_kappa']:.3f} "
                     f"(n = {r['direction_n']})")
        if "origin_accuracy" in r:
            st.write(f"Grain origin accuracy: {r['origin_accuracy']:.3f} (n = {r['origin_n']})")
        if "duplicates" in r:
            dd = r["duplicates"]
            st.write(f"Duplicate detection: precision {dd['precision']:.3f}, recall on sample "
                     f"{dd['recall_on_sample']:.3f} (n = {dd['n_pairs']} pairs)")
    sis = engine.load_sis()
    if sis:
        st.markdown("##### Expert ranking of sources")
        e = sis["table"][sis["table"]["eligible"]][["source"]].copy()
        e["expert_rank"] = None
        ed = st.data_editor(e, hide_index=True, width="stretch",
                            column_config={"expert_rank": st.column_config.NumberColumn(min_value=1, step=1)})
        ra = validation.ranking_agreement(sis["table"], ed)
        if ra:
            st.write(f"Spearman ρ = {ra['spearman_rho']:.3f} (p = {ra['p_value']:.3f}, n = {ra['n_sources']})")

# ============================================================================ Reports
elif page == "Reports":
    st.title("Reports")
    st.caption("Excel: every table of every stage. HTML: methods and results in paper format "
               "(numbered tables and figures), suitable as an appendix.")
    if not need("extraction"):
        st.stop()
    demo = (config.WORKSPACE / "samples" / ".demo_active").exists()
    c1, c2 = st.columns(2)
    if c1.button("Build Excel workbook"):
        st.session_state["xlsx"] = report.excel()
    if "xlsx" in st.session_state:
        c1.download_button("Download Excel", st.session_state["xlsx"], "grain_news_results.xlsx")
    if c2.button("Build academic report (HTML)"):
        st.session_state["html"] = report.academic_html(demo)
    if "html" in st.session_state:
        c2.download_button("Download HTML", st.session_state["html"], "grain_news_report.html")

# ============================================================================ Settings
elif page == "Settings":
    st.title("Settings")
    st.markdown("##### Claude connection")
    st.caption("Either an API key (kept in memory for this server process only, never written to disk) or "
               "a Claude Console sign-in on this machine (`ant auth login`), which the SDK picks up "
               "automatically. A claude.ai subscription does not provide API access.")
    key = st.text_input("API key", type="password")
    if st.button("Use this key") and key:
        os.environ["ANTHROPIC_API_KEY"] = key.strip()
        os.environ.pop("GI_OFFLINE", None)
        llm._client = None
        st.rerun()
    st.write(f"Status: {'connected' if llm.available() else 'not connected'}")
    if llm.available() and st.button("Test connection"):
        try:
            r = llm.json_call("Reply with ok=true.", "Test", {"type": "object", "properties": {"ok": {"type": "boolean"}},
                              "required": ["ok"], "additionalProperties": False}, config.RELEVANCE_MODEL, "low", 200)
            st.success(f"Connected ({r.get('_model')}).")
        except Exception as e:
            st.error(str(e))
    st.markdown("##### Models")
    c1, c2 = st.columns(2)
    config.EXTRACTION_MODEL = c1.text_input("Extraction model", config.EXTRACTION_MODEL)
    config.RELEVANCE_MODEL = c2.text_input("Relevance model", config.RELEVANCE_MODEL)
    st.caption("Responses are cached in the workspace; re-running a stage with unchanged inputs costs nothing.")
    st.markdown("##### Workspace")
    st.code(str(config.WORKSPACE))
