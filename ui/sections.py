"""Result views. Each shows one chart first, one plain takeaway, and the method in an expander."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gi import charts, config, engine, prices, refine, store
from gi.charts import BLUE, GREY, INK, LIGHT, RED, style
from gi.decisions import load_all
from gi.sources import LABELS
from ui.common import chart, flow, how, panels, table, takeaway, version  # noqa: F401

GREEN = "#2e6b30"


# ------------------------------------------------------------------ 1 collect
def collect():
    a = store.query("SELECT substr(date, 1, 4) AS year, publication FROM articles")
    if a.empty:
        st.info("No articles yet.")
        return
    top = a["publication"].value_counts().index[:6]
    a["source"] = a["publication"].where(a["publication"].isin(top), "other")
    t = a.groupby(["year", "source"]).size().unstack(fill_value=0)
    fig = go.Figure([go.Bar(x=t.index, y=t[c], name=c, marker_color=charts.SERIES[i % 6] if c != "other" else LIGHT)
                     for i, c in enumerate(t.columns)])
    fig.update_layout(barmode="stack")
    chart(style(fig, "", 300, "articles"))
    takeaway(f"Busiest year: {a['year'].value_counts().idxmax()}. "
             f"Largest source: {a['publication'].value_counts().index[0]}.")


# ------------------------------------------------------------------ 2 clean
def clean():
    f = store.read("funnel")
    f = f[f["step"].isin(["collected", "after_preprocessing", "after_exact_dedup", "after_near_dedup"])]
    if f.empty:
        return
    n = dict(zip(f["step"], f["n"]))
    labels = {"collected": "collected", "after_preprocessing": "valid date and language",
              "after_exact_dedup": "after removing exact copies", "after_near_dedup": "after removing near-copies"}
    fig = go.Figure(go.Bar(x=f["n"], y=f["step"].map(labels), orientation="h", marker_color=BLUE,
                           text=[f"{v:,}" for v in f["n"]], textposition="auto"))
    fig.update_yaxes(autorange="reversed")
    chart(style(fig, "", 220))
    dup = 1 - n.get("after_near_dedup", 0) / max(n.get("after_preprocessing", 1), 1)
    takeaway(f"{dup:.0%} of the articles repeat another article (syndication, re-publication). "
             f"{n.get('after_near_dedup', 0):,} unique stories remain.")
    how("Exact copies: identical text after normalisation. Near-copies: articles published within 7 days whose "
        "word-pair profiles (TF-IDF) have cosine similarity ≥ 0.8. Each group keeps its earliest article; "
        "the group size is kept as a measure of how widely a story spread.")


# ------------------------------------------------------------------ 3 relevance
def relevance():
    rel = store.read("relevance")
    if rel.empty:
        return
    ids = refine.final_relevant_ids(rel)
    cl = store.read("clean", ["id", "date", "publication", "title"])
    ex = rel.merge(cl, on="id")
    pick = pd.concat([ex[ex["id"].isin(ids)].sample(min(4, len(ids)), random_state=1).assign(decision="relevant"),
                      ex[~ex["id"].isin(ids)].sample(min(3, (~ex["id"].isin(ids)).sum()), random_state=1)
                      .assign(decision="not relevant")])
    st.caption("Examples")
    table(pick, ["decision", "title"])
    takeaway(f"{len(ids) / max(len(rel), 1):.0%} of unique stories concern Romania's grain trade; "
             "the rest mention the words in another context.")
    how("Screening runs in tiers. A keyword test first discards articles without grain and Romania/Black Sea "
        "terms. A classifier trained on Claude-labelled examples then scores the rest, and only uncertain "
        "cases (plus a 2% audit sample) go to Claude. Without Claude, a transparent keyword score is used.")


# ------------------------------------------------------------------ 4 coding
def coding():
    d, _ = panels(version())
    if d.empty:
        return
    q = d.assign(q=d["date"].dt.to_period("Q").astype(str))
    t = q.groupby(["q", "direction"]).size().unstack(fill_value=0)
    fig = go.Figure()
    for k, col in (("bullish", BLUE), ("bearish", RED), ("neutral", LIGHT)):
        if k in t:
            fig.add_trace(go.Bar(x=t.index, y=t[k], name=k, marker_color=col))
    fig.update_layout(barmode="stack")
    chart(style(fig, "", 300, "articles per quarter"))
    top = d["primary_category"].value_counts()
    takeaway(f"Most frequent theme: {top.index[0]} ({top.iloc[0] / len(d):.0%}). "
             f"{(d['direction'] == 'bullish').mean():.0%} of articles point to higher prices, "
             f"{(d['direction'] == 'bearish').mean():.0%} to lower.")
    with st.expander("Example coded articles"):
        table(d.sample(min(6, len(d)), random_state=2)[["title", "primary_category", "direction", "intensity"]])
    how("Each article is coded for theme (production, trade, geopolitics, logistics, policy, opportunity), "
        "the commodity it affects, and its likely price direction with an intensity from 0 to 3. Bullish = "
        "points to higher prices (e.g. export ban, drought), bearish = lower (e.g. record harvest).")


# ------------------------------------------------------------------ 5 sources
def sources():
    sis = engine.load_sis()
    if not sis:
        return
    t = sis["table"]
    e = t[t["eligible"]].sort_values("SIS")
    fig = go.Figure(go.Bar(x=e["SIS"], y=e["source"], orientation="h", marker_color=BLUE,
                           text=e["SIS"].round(2), textposition="auto"))
    chart(style(fig, "", 60 + 26 * len(e), xtitle="Source Intelligence Score (0–1)"))
    best, worst = e.iloc[-1], e.iloc[0]
    tau = sis.get("sensitivity_stats", {}).get("mean_kendall_tau")
    takeaway(f"Most informative source: {best['source']}; least: {worst['source']}."
             + (f" The ranking is stable when the criteria weights change (Kendall τ = {tau:.2f})." if tau else ""))
    s = st.selectbox("Why this score?", e["source"].iloc[::-1].tolist())
    st.caption(t.set_index("source").loc[s, "explanation"])
    how("SIS combines three criteria, each scaled 0–1 across sources: " + ", ".join(
        f"**{LABELS[c]}**" for c in sis["criteria"]) + ". Relevance = share of the source's articles that are "
        "relevant; specificity = how many concrete facts (quantities, places, events) an article has; "
        "contribution = how often the source is first with a story rather than repeating others. Small sources "
        "are shrunk towards the average so a few lucky articles cannot top the ranking.")


# ------------------------------------------------------------------ 6 indicators
def indicators(inst: str):
    d, pns = panels(version())
    pn = pns["W"]
    col = f"MSI_{config.signal_of(inst)}"
    if col not in pn:
        st.info(f"No coded news for {inst}.")
        return
    px = prices.daily_panel(prices.load())
    fig = go.Figure()
    fig.add_trace(go.Bar(x=pn.index, y=pn[col], name="news signal (MSI, weekly)",
                         marker_color=np.where(pn[col] >= 0, BLUE, RED), opacity=.55))
    if inst in px:
        p = px[inst].dropna()
        fig.add_trace(go.Scatter(x=p.index, y=p, name=f"{inst} price", yaxis="y2", line=dict(color=INK, width=1.2)))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, title="price"))
    chart(style(fig, "", 340, "net news signal"))
    hi = pn[col].abs().idxmax()
    takeaway(f"Strongest news week: {hi:%d %b %Y} (signal {pn.loc[hi, col]:+.1f}). "
             "Blue weeks: news pointed to higher prices; red: lower.")
    more = stories(inst) or ""
    how("MSI (Market Signal Index) for a week = sum over that week's relevant articles of direction "
        "(+1 bullish, −1 bearish) × intensity (0–3). It summarises what the news said about prices that week.\n\n"
        + more)


@st.cache_data(show_spinner=False, max_entries=4)
def _story_events(_v: str):
    from gi import signal as newsig
    d, _ = panels(_v)
    w, pw = newsig.weights_at(newsig.article_outcomes(d, prices.load()))
    return newsig.story_events(d, w, pw)


def stories(inst: str):
    """Versions of the same news merged into stories, cross-checked, and followed over time."""
    ev = _story_events(version())
    e = ev[ev["inst"] == config.signal_of(inst)]
    if e.empty:
        return ""
    g = e.groupby("story")
    last = g.tail(1).set_index("story")
    n_st = len(last)
    multi = last["story_sources"] >= 2
    conf = g["confirm"].apply(lambda v: (v != 0).any())
    disp = g["dispute"].sum() > 0
    st.markdown("<div class='stepq' style='font-size:1rem'>One story, many versions</div>", unsafe_allow_html=True)
    flow(f"{len(e):,}", "articles", "group versions", f"{n_st:,}", "stories")
    c = st.columns(3)
    c[0].metric("Confirmed by a 2nd source", f"{conf.mean():.0%}")
    c[1].metric("Disputed by a later version", f"{disp.mean():.0%}")
    c[2].metric("Single source only", f"{(~multi).mean():.0%}")
    # example: the story with most versions and some disagreement in the last two years
    recent = e[e["date"] >= e["date"].max() - pd.Timedelta(days=730)]
    sizes = recent.groupby("story").agg(n=("id", "size"), dis=("dispute", "sum"), src=("publication", "nunique"))
    if len(sizes):
        sid = sizes.sort_values(["dis", "src", "n"], ascending=False).index[0]
        x = e[e["story"] == sid].copy()
        x["story signal after it"] = x["weighted_signal"].cumsum().round(2)
        x["agreement"] = x["consensus"].map(lambda v: f"{v:.0%}")
        x["event"] = np.where(x["new_story"] == 1, "first report",
                              np.where(x["confirm"] != 0, "confirmed", np.where(x["dispute"] == 1, "disputed", "")))
        x["date"] = x["date"].dt.strftime("%d %b %Y")
        st.caption(f"Example: {x['primary_category'].iloc[0]} story on {inst}, {len(x)} versions from "
                   f"{x['publication'].nunique()} sources")
        table(x[["date", "publication", "title", "direction", "source_weight", "event", "story signal after it",
                 "agreement"]].rename(columns={"publication": "source", "source_weight": "source weight"}))
    return ("Articles on the same commodity and theme, each published within 3 days of the previous one (14 days "
        "at most), are versions of one story. The story is updated article by article, using only what was "
        "known on that day: its signal is the source-weighted vote of all versions so far, so a repeat that "
        "agrees adds nothing and a contradicting version pulls the signal back. A story counts as confirmed "
        "when a second independent source agrees (agreement ≥ 60%), and as disputed when a later version points "
        "the other way. Confirmations, disputes and new stories are inputs of the decision models. Source "
        "weights come from each source's record: how often its articles pointed the right way over the next "
        "five trading days.")


# ------------------------------------------------------------------ 7 evidence
def _ll_verdict(ll: pd.DataFrame, unit="week") -> str:
    if ll.empty:
        return "Not enough data."
    sig = ll[ll["p_value"] < 0.05]
    lead = sig[sig["lag_weeks"] > 0]
    if len(lead):
        r = lead.loc[lead["pearson_r"].abs().idxmax()]
        return (f"Yes: news is followed by price moves {int(r['lag_weeks'])} {unit}(s) later "
                f"(r = {r['pearson_r']:.2f}, p = {r['p_value']:.3f}).")
    if len(sig):
        r = sig.loc[sig["pearson_r"].abs().idxmax()]
        when = "in the same" if r["lag_weeks"] == 0 else "after the"
        return f"Partly: news and prices move together {when} {unit} (r = {r['pearson_r']:.2f}), but news does not lead."
    return "No: no lag shows a correlation beyond chance (all p ≥ 0.05)."


def lead_verdict(inst: str) -> tuple[str, str]:
    """Short form for the step header: (big text, label)."""
    eng = engine.load_engine() or {}
    ll = eng.get("evidence", {}).get(inst, {}).get("lead_lag", pd.DataFrame())
    if ll.empty:
        return "–", "not tested"
    sig = ll[(ll["p_value"] < 0.05) & (ll["lag_weeks"] > 0)]
    if len(sig):
        k = int(sig.loc[sig["pearson_r"].abs().idxmax(), "lag_weeks"])
        return f"{k} week{'s' if k > 1 else ''}", "news leads prices by"
    if (ll["p_value"] < 0.05).any():
        return "together", "news and prices move"
    return "no link", "found beyond chance"


def evidence(inst: str):
    eng = engine.load_engine()
    if not eng or inst not in eng.get("evidence", {}):
        return
    e = eng["evidence"][inst]
    st.markdown("**Correlation of the signal with later price changes**")
    chart(charts.lead_lag(e["lead_lag"]), 280)
    takeaway(_ll_verdict(e["lead_lag"]))
    how("For each lag k, the correlation between this week's news signal and the price change k weeks later. "
        "Bars to the right of zero: news first, prices after (what a predictive signal needs). Left: prices "
        "moved first. Red bars are significant at 5%.")
    hm = e.get("heatmap")
    if hm is not None and len(hm):
        st.markdown("**Which news measures line up with later prices**")
        z = hm.values
        fig = go.Figure(go.Heatmap(z=z, x=hm.columns, y=hm.index, zmin=-.3, zmax=.3,
                                   colorscale=[[0, RED], [.5, "white"], [1, BLUE]],
                                   text=np.round(z, 2), texttemplate="%{text}", showscale=False))
        fig.update_yaxes(autorange="reversed")
        chart(style(fig, "", 60 + 24 * len(hm)))
        best = hm.drop(columns=[c for c in hm.columns if c.endswith("+0")], errors="ignore").abs().stack()
        if len(best):
            (var, lag), v = best.idxmax(), hm.loc[best.idxmax()]
            takeaway(f"Largest forward correlation: {var} → price {lag} (r = {v:+.2f}). "
                     "|r| below about 0.1 is weak.")
        how("Each cell: correlation between a weekly news variable (rows) and the price change in a later week "
            "(columns). CAT_ = signed signal of one theme; GDELT_ = media volume or tone; RI = risk index.")
    es = eng.get("event_study", {})
    if len(es.get("path", [])):
        st.markdown("**Prices around strong news (day 0 = publication)**")
        chart(charts.event_path(es["path"]), 300)
        t = es["tests"]
        post = t[t["window"] == "post [+2,+5]"].set_index("direction")
        parts = [f"{k}: {post.loc[k, 'mean_CAR'] * 100:+.2f}% (p = {post.loc[k, 'p_value']:.3f})" for k in post.index]
        takeaway("Price change 2–5 trading days after publication, beyond normal drift — " + "; ".join(parts) + ".")
        how("For every strong article (intensity ≥ 2) the daily price change is compared with that commodity's "
            "normal daily change (average over days −60 to −11). The lines average these abnormal changes, "
            "cumulated, for bullish and bearish news separately.")


# ------------------------------------------------------------------ 8 decisions
def decisions():
    eng = engine.load_engine()
    if not eng or not eng.get("decisions"):
        return
    from gi.site import _with_compact
    st_ = _with_compact(engine.summary_table(eng), eng)

    def verdict(r):
        # primary test: compact model vs the same model without news, paired log-loss, BH-corrected
        if pd.isna(r["q_logloss"]):
            return "unclear"
        if r["q_logloss"] < 0.05 and r["logloss_gain"] > 0:
            return "yes"
        return "unclear" if r["logloss_gain"] > 0 else "no"

    st_["news helps?"] = st_.apply(verdict, axis=1)
    fig = go.Figure()
    lab = st_["decision"].str.replace(" (daily)", "", regex=False) + " · " + st_["instrument"]
    fig.add_trace(go.Bar(y=lab, x=st_["no_news_bal_acc"], name="best without news", orientation="h", marker_color=LIGHT))
    fig.add_trace(go.Bar(y=lab, x=st_["bal_acc"], name="with news", orientation="h", marker_color=BLUE))
    fig.add_trace(go.Scatter(y=lab, x=st_["chance"], mode="markers", name="chance",
                             marker=dict(symbol="line-ns", size=16, line=dict(width=2, color=INK))))
    fig.update_yaxes(autorange="reversed")
    chart(style(fig, "", 80 + 30 * len(st_), xtitle="balanced accuracy (black tick = chance: 1 / number of options)"))
    n_yes = (st_["news helps?"] == "yes").sum()
    takeaway(f"News clearly improves the forecasts (lower log-loss than the same model without news, q < 0.05) "
             f"in {n_yes} of {len(st_)} decision × commodity cases.")

    st.markdown("<div class='stepq' style='font-size:1rem'>When it is confident, how often is it right?</div>",
                unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=lab, x=st_["confident_accuracy"], orientation="h", marker_color=BLUE,
                         text=[(f"{a:.0%} · {s:.0%} of periods" if pd.notna(a) else "no confident calls")
                               for a, s in zip(st_["confident_accuracy"], st_["confident_share"])],
                         textposition="outside", showlegend=False))
    fig.add_trace(go.Scatter(y=lab, x=st_["chance"], mode="markers", showlegend=False,
                             marker=dict(symbol="line-ns", size=16, line=dict(width=2, color=INK))))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 1.05])
    chart(style(fig, "", 80 + 30 * len(st_), xtitle="share of confident calls that were right"))
    short = st_[st_["decision"].isin(_short_names())]
    short = short[short["confident_accuracy"].notna()]
    if len(short):
        w = short["confident_share"] * short["n"]
        acc = float((short["confident_accuracy"] * w).sum() / w.sum())
        takeaway(f"Short-horizon decisions: when the system was confident it was right {acc:.0%} of the time "
                 f"({float(w.sum() / short['n'].sum()):.0%} of periods).")

    st.markdown("<div class='stepq' style='font-size:1rem'>What does the answer rest on?</div>", unsafe_allow_html=True)
    g = pd.DataFrame({"input": ["Prices & season only", "News only", "News + prices & season"],
                      "bal_acc": [st_["price_core_bal_acc"].mean(), st_["news_only_bal_acc"].mean(),
                                  st_["compact_bal_acc"].mean()]})
    fig = go.Figure(go.Bar(x=g["bal_acc"], y=g["input"], orientation="h", marker_color=[LIGHT, BLUE, INK],
                           text=[f"{v:.3f}" for v in g["bal_acc"]], textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0.3, max(0.75, g["bal_acc"].max() + .05)])
    chart(style(fig, "", 190, xtitle="average balanced accuracy, all decisions (same compact model)"))
    with st.expander("Table"):
        table(st_, ["decision", "instrument", "news helps?", "logloss_gain", "q_logloss", "compact_bal_acc",
                    "price_core_bal_acc", "news_only_bal_acc", "bal_acc", "no_news_bal_acc", "price_season_bal_acc",
                    "confident_accuracy", "confident_share", "q_model"])
    how("Every question has two or three options (e.g. sell, wait, buy); each option is right when the price "
        "then moves in its band (e.g. falls more than 1% in a week). One model chooses among all options. Models are trained only on the past and tested on the following months, "
        "repeatedly (walk-forward). Balanced accuracy averages the hit rate on 'yes' and on 'no' periods, "
        "so always giving the usual answer scores the chance level (0.33 with three options, 0.5 with two). "
        "A call is 'confident' when the chosen option leads the next one by at least 20 points (fixed in "
        "advance). The models see three groups of inputs: the news "
        "signal (with sources weighted by their track record up to that date), price history (recent change, "
        "momentum, volatility, distance from the one-year average) and the time of year. 'News only' and "
        "'Prices & season only' are the same model given one group, to show what each adds. The q-value is the chance the gain over the no-news "
        "baseline is luck, corrected for testing many cases; below 0.05 counts as real.")


# ------------------------------------------------------------------ 10 conclusion
@st.cache_data(show_spinner=False, max_entries=2)
def _effect(_v: str, dataset: str, cutoff: str | None = None):
    from gi import effect
    from ui.replay_view import _cutoff, _run
    cutoff = cutoff or str(_cutoff(_v).date())
    eng = engine.load_engine()
    dec = next((x for x in load_all() if x.key == "five_day"), None)
    reps = {}
    if dec is not None:
        for inst in eng["instruments"]:
            it = eng["decisions"].get((dec.key, inst))
            if it:
                reps[inst] = _run(_v, dataset, dec.key, inst, cutoff, it["best_model"])
    p = prices.load()
    return effect.report(_story_events(_v), p, engine.daily_instruments(p, eng["instruments"]), reps, dec.K if dec else 3,
                         engine.summary_table(eng))


def conclusion():
    from gi.config import dataset
    from gi.effect import MOVE_DAYS, MOVE_PCT
    eng = engine.load_engine()
    if not eng or not eng.get("decisions"):
        st.info("Train the decision models first (step 8).")
        return
    R = _effect(version(), dataset())
    ew, ag = R["early"], R["agility_summary"]
    M = ew["moves"]
    if M.empty:
        st.info("No large price moves found.")
        return
    flow(f"{len(M)}", "big price moves", "was there news first?", f"{ew['coverage']:.0%}",
         f"warned · median {ew['median_lead']:.0f} days earlier")

    st.markdown("<div class='stepq' style='font-size:1rem'>1 · How many days earlier does it warn?</div>",
                unsafe_allow_html=True)
    c = st.columns(3)
    c[0].metric("Early-warning lead", f"{ew['median_lead']:.0f} trading days",
                help="Median, over warned moves: from the first news story pointing the right way to the day the "
                     "market had made half of the move.")
    c[1].metric("Big moves warned", f"{ew['coverage']:.0%}",
                help="Share of big moves preceded by a new story on the same commodity pointing the same way.")
    c[2].metric("Warned ≥ 3 days ahead", f"{ew['share_lead_ge3']:.0%}", help="Among warned moves.")
    by = ew["by_category"].dropna(subset=["mean_lead_days"]).sort_values("mean_lead_days")
    fig = go.Figure(go.Bar(x=by["mean_lead_days"], y=by["category"], orientation="h", marker_color=BLUE,
                           text=[f"{l:.1f} days · {cv:.0%} of moves · {ct:.0%} of alarms true"
                                 for l, cv, ct in zip(by["mean_lead_days"], by["coverage"], by["came_true"])],
                           textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[0, by["mean_lead_days"].max() * 2.2])
    chart(style(fig, "", 70 + 34 * len(by), xtitle="average trading days before the market showed the move"))
    takeaway(f"By theme: {by.iloc[-1]['category']} news warned earliest ({by.iloc[-1]['mean_lead_days']:.1f} days on average). "
             f"Strong stories were followed by a big move their way {ew['came_true']:.0%} of the time "
             f"(by chance: {ew['chance']:.0%}).")

    st.markdown("<div class='stepq' style='font-size:1rem'>2 · How much does the market depend on the news?</div>",
                unsafe_allow_html=True)
    c = st.columns(3)
    c[0].metric("News pointed the right way", f"{ew['coverage']:.0%}", help="Before big moves.")
    c[1].metric("…the wrong way", f"{ew['wrong_way_coverage']:.0%}",
                help="Same count with stories pointing against the move: what news without information would give.")
    c[2].metric("News share of decision weight", f"{R['news_weight_share']:.0%}",
                help="Average share of the 5-day decision's weight that came from news inputs (rest: prices, season).")
    takeaway(f"Dependence: right-way news came before {R['dependence_points']:.0f} points more of the big moves "
             f"than wrong-way news. News carries on average {R['news_weight_share']:.0%} of the weight in the "
             "5-day decision.")

    st.markdown("<div class='stepq' style='font-size:1rem'>3 · How much agility does it add?</div>",
                unsafe_allow_html=True)
    if ag:
        c = st.columns(3)
        c[0].metric("Agility gain", f"{ag['agility_gain']:+d} days",
                    help=f"With news the decision is reliable (≥ 75% of moves get the right option) from day "
                         f"{ag['reliable_day_news']} relative to the market showing the move; without news from day "
                         f"{ag['reliable_day_no_news']}. Per-move median: {ag['median_gain']:+.0f} days.")
        c[1].metric("Earlier than without news", f"{ag['earlier']:.0%}",
                    help=f"Same: {ag['same']:.0%} · later: {ag['later']:.0%}")
        c[2].metric("Right before the market", f"{ag['right_before_news']:.0%}",
                    help=f"Without news: {ag['right_before_no_news']:.0%}. Share of right answers in the 10 days "
                         "before the market showed the move.")
        C = R["agility_curve"]
        fig = go.Figure()
        fig.add_vrect(x0=-10.5, x1=-0.5, fillcolor="#f2f2f0", line_width=0, layer="below")
        fig.add_trace(go.Scatter(x=C["day"], y=C["news"], name="with news", line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=C["day"], y=C["no_news"], name="without news", line=dict(color=GREY, width=2, dash="dot")))
        fig.add_hline(y=.75, line_dash="dot", line_color=INK, line_width=1)
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        chart(style(fig, "", 260, "share giving the right option", xtitle="trading days from the day the market showed the move"))
        with st.expander("By commodity"):
            t = R["agility_by_instrument"][["instrument", "moves", "median_gain", "earlier", "same", "later",
                                            "right_before_news", "right_before_no_news"]]
            table(t)

    st.markdown("<div class='stepq' style='font-size:1rem'>Conclusion</div>", unsafe_allow_html=True)
    lines = [f"**Early warning:** news announced {ew['coverage']:.0%} of big price moves, a median "
             f"**{ew['median_lead']:.0f} trading days** before the market showed them "
             f"(right-way {ew['coverage']:.0%} vs wrong-way {ew['wrong_way_coverage']:.0%})."]
    if ag:
        lines.append(f"**Agility:** with news, the 5-day decision becomes reliable (≥ 75% right) "
                     f"**{ag['agility_gain']:+d} days** earlier than the same model without news (day "
                     f"{ag['reliable_day_news']} vs {ag['reliable_day_no_news']} relative to the market showing the "
                     f"move); per move it was earlier in {ag['earlier']:.0%} of cases, later in {ag['later']:.0%}.")
    if "skill_gain" in R:
        lines.append(f"**Decisions:** balanced accuracy {R['skill_over_chance_news'] * 100:+.1f} points over chance with "
                     f"news vs {R['skill_over_chance_no_news'] * 100:+.1f} without; a clear, non-random gain in "
                     f"{R['clear_gain']} of {R['cases']} question × commodity cases.")
    st.markdown("\n\n".join("- " + x for x in lines))
    how(f"Big move: a change over {MOVE_DAYS} trading days in the largest {100 - MOVE_PCT}% for that commodity "
        f"(at least {min(ew['thresholds'].values()):.0f}–{max(ew['thresholds'].values()):.0f}%); overlapping moves "
        "are counted once. The market 'shows' a move on the first day half of it has happened. A move is warned when "
        "a new story on the same commodity, pointing the same way, appeared from 5 days before the move began until "
        "that day; the lead is counted from the earliest such story. Wrong-way news is the same count for stories "
        "pointing against the move: the level news without information would reach. Agility uses the 5-day "
        "decision on dates after the cutoff only (model frozen): for how many days before the market showed the "
        "move it had already been giving the right option without interruption, with news and with the same model "
        "without news. These are measurements on past data, not guarantees.")


def _short_names():
    return {x.name for x in load_all() if x.outcome == "return" and
            ((x.freq == "D" and x.horizon <= 10) or (x.freq == "W" and x.horizon <= 2))}


__all__ = ["collect", "clean", "relevance", "coding", "sources", "indicators", "evidence", "decisions",
           "GREEN", "load_all"]
