"""Static website export (for Vercel or any static host).

Builds site/index.html: the same nine-step flow as the app, with charts and the
"Ask the system" step precomputed from the current dataset. No server is needed.

  python -m gi.site [crawl|demo]
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import charts, config, engine, prices, refine, replay, store
from .charts import BLUE, GREY, INK, LIGHT, RED, style
from .decisions import load_all
from .model import returns

OUT = config.ROOT / "site"
GREEN = "#2e6b30"
MIN_TEST = {"W": 26, "D": 100}   # out-of-sample periods a decision needs before its results are shown


def _fig(fig: go.Figure, height: int | None = None, lay: dict | None = None) -> dict:
    if height:
        fig.update_layout(height=height)
    fig.update_layout(legend=dict(orientation="h", y=-0.25, x=0), margin=dict(l=50, r=10, t=10, b=40))
    if lay:
        fig.update_layout(**lay)
    return json.loads(fig.to_json())


def _flow(a, al, verb, b, bl) -> str:
    return (f"<div class='flow'><div class='fbox'><div class='fnum'>{a}</div><div class='flab'>{al}</div></div>"
            f"<div class='fverb'>{verb}</div><div class='fbox out'><div class='fnum'>{b}</div>"
            f"<div class='flab'>{bl}</div></div></div>")


# advice colours: a diverging pair (act against a fall / act on a rise) with a grey "do nothing"
# midpoint; the pair is validated for colour-blind separation and contrast on white
ADV_DOWN, ADV_HOLD, ADV_UP = "#d6453d", "#a3a3a3", "#2f74c9"


def _option_colors(dec) -> list[str]:
    if dec.outcome != "return":
        return [ADV_HOLD] * (dec.K - 1) + [ADV_DOWN]
    return [ADV_DOWN, ADV_UP] if dec.K == 2 else [ADV_DOWN] + [ADV_HOLD] * (dec.K - 2) + [ADV_UP]


def _with_compact(st_: pd.DataFrame, eng: dict) -> pd.DataFrame:
    """Adds the balanced accuracy of the compact logistic model (the twin of price_core)."""
    st_ = st_.copy()
    st_["compact_bal_acc"] = [
        eng["decisions"][(k, i)]["metrics"].set_index("model")["balanced_accuracy"].get("Logistic regression", np.nan)
        for k, i in zip(st_["key"], st_["instrument"])]
    for c in ("logloss_gain", "q_logloss", "price_core_bal_acc"):
        if c not in st_:
            st_[c] = np.nan
    return st_


def _pct(v) -> str:
    return "–" if v is None or pd.isna(v) else f"{v:.0%}"


def _take(t: str) -> str:
    return f"<div class='take'>{t}</div>"


def _why(t: str) -> str:
    return f"<details><summary>Why</summary><div>{t}</div></details>"


def build(dataset: str | None = None, cutoff: str | None = None) -> Path:
    """cutoff: date the replays learn up to; default follows the news period (replay.default_cutoff)."""
    if dataset:
        config.set_dataset(dataset)
    eng, sis = engine.load_engine(), engine.load_sis()
    if not eng or not sis:
        raise RuntimeError("Run the analysis on this dataset first.")
    f = store.read("funnel")
    fn = dict(zip(f["step"], f["n"]))
    d, pns = engine.panels(weighted=False)
    if cutoff is None:
        cutoff = str(replay.default_cutoff(*replay.news_period(d)).date())
    p = prices.load()
    ws = engine.WeightedSignal(d, p)
    px = prices.daily_panel(p)
    figs, steps = {}, []
    num = lambda x: f"{int(x):,}"  # noqa: E731

    # 1 collect
    a = store.query("SELECT id, substr(date, 1, 4) AS year, publication FROM articles")
    dd = store.read("dedup", ["id", "is_canonical"])
    canon = set(dd["id"][dd["is_canonical"].astype(bool)]) if len(dd) else set(a["id"])
    rel_ids = refine.final_relevant_ids(store.read("relevance"))
    a["kind"] = np.where(a["id"].isin(rel_ids), "about Romania's grain trade",
                         np.where(a["id"].isin(canon), "other topics", "copies of a story"))
    t = a.groupby(["year", "kind"]).size().unstack(fill_value=0)
    kinds = [("about Romania's grain trade", BLUE), ("other topics", LIGHT), ("copies of a story", "#e8e8e8")]
    fig = go.Figure([go.Bar(x=t.index, y=t[k], name=k, marker_color=c) for k, c in kinds if k in t])
    fig.update_layout(barmode="stack")
    figs["collect"] = _fig(style(fig, "", 300, "headlines found"))
    n_art, a_sites = len(a), int(a["publication"].nunique())
    n_rel_year = t.get("about Romania's grain trade", pd.Series(dtype=int))
    years = sorted(a["year"].unique())
    missing = [str(y) for y in range(int(years[0]), int(years[-1]) + 1) if str(y) not in years] if years else []
    crawl = config.dataset() == "crawl"
    label = config.DATASETS[config.dataset()] + (" · real prices (EC Romania, CBOT)" if prices.is_real(p) else " · synthetic prices")
    busiest = n_rel_year.idxmax() if len(n_rel_year) else a["year"].value_counts().idxmax()
    pinfo = prices.info(p)
    real = prices.is_real(p)
    unit = dict(zip(pinfo["instrument"], pinfo["unit"])) if len(pinfo) else {}
    name = config.instrument_name
    prow = "".join(
        f"<tr><td>{html.escape(name(r.instrument))}</td><td>{html.escape(str(r.source))}</td>"
        f"<td>{html.escape(r.unit or '')}</td><td>{'weekly' if r.freq == 'W' else 'daily'}</td>"
        f"<td>{r.first:%Y-%m-%d} – {r.last:%Y-%m-%d}</td></tr>" for r in pinfo.itertuples())
    cov = pns["W"].attrs.get("covered_share")
    cov_txt = (f" News collection is complete for {cov:.0%} of weeks so far; weeks still being collected are "
               "left out of every test and shown as gaps." if cov is not None and cov < 0.999 else "")
    price_html = ("<h4>Prices used</h4><table class='ex'><tr><td><b>series</b></td><td><b>source</b></td>"
                  "<td><b>unit</b></td><td><b>frequency</b></td><td><b>period</b></td></tr>" + prow + "</table>"
                  + ("<p class='small'>All prices are real market data. Romanian prices are the weekly national "
                     "averages Romania reports to the European Commission, dated on the day they are published "
                     "(the Thursday after the reporting week), so no test uses a price before it was known. "
                     "Isolated reporting errors (a jump reversed the next week) are replaced by the local median. "
                     "CBOT futures are daily settlements of the front-month contract; they are the world-market "
                     "context for the Romanian prices and the basis of the daily (five-day) question." + cov_txt + "</p>"
                     if real else "<p class='small bad'>Synthetic test prices: results have no empirical meaning.</p>"))
    steps.append(("Collect", "What news is there?",
                  _flow(f"{num(len(a))}" if crawl else "test archive",
                        "full-text articles from a fixed panel of news sites" if crawl else "synthetic news + prices",
                        "keep grain × Romania", num(len(rel_ids & set(a["id"]))),
                        f"relevant stories · {a[a['id'].isin(rel_ids)]['publication'].nunique()} sources")
                  + "<div class='chart' id='collect'></div>"
                  + _take(f"Most grain news: {busiest}. Most of what the search returns is off-topic or repeated; "
                          "only the blue part is used."
                          + (f" Not collected yet: {', '.join(missing)}." if crawl and missing else ""))
                  + price_html
                  + _why("Our own crawlers read the public article lists (sitemaps, site search) of 40 news and farming "
                         "sites and keep stories whose title has a grain term; the full text is read from each public "
                         "page, respecting robots.txt. The model uses only the sites whose articles cover every month "
                         "evenly (a fixed panel), so a quiet week means little news, not a gap in collection." if crawl else
                         "A synthetic archive in which news has a known, delayed effect on prices. It checks that the "
                         "method finds an effect when one exists.")))

    # 2 clean
    dup = 1 - fn.get("after_near_dedup", 0) / max(fn.get("after_preprocessing", 1), 1)
    ff = f[f["step"].isin(["collected", "after_preprocessing", "after_exact_dedup", "after_near_dedup"])]
    lab = {"collected": "collected", "after_preprocessing": "valid date and language",
           "after_exact_dedup": "exact copies removed", "after_near_dedup": "near-copies removed"}
    fig = go.Figure(go.Bar(x=ff["n"], y=ff["step"].map(lab), orientation="h", marker_color=BLUE,
                           text=[f"{v:,}" for v in ff["n"]], textposition="auto"))
    fig.update_yaxes(autorange="reversed")
    figs["clean"] = _fig(style(fig, "", 220))
    steps.append(("Clean", "How many different stories?",
                  _flow(num(fn.get("collected", 0)), "articles", "merge copies", num(fn.get("after_near_dedup", 0)),
                        f"stories · {dup:.0%} were copies")
                  + "<div class='chart' id='clean'></div>"
                  + _take(f"{dup:.0%} of articles repeat a story already published (syndication, re-posts).")
                  + _why("Exact copies have identical text. Near-copies are published within 7 days and share most "
                         "word pairs (cosine similarity ≥ 0.8). Each story keeps its earliest version; the number "
                         "of copies is kept as a measure of how widely it spread.")))

    # 3 relevance
    rel = store.read("relevance")
    ids = refine.final_relevant_ids(rel)
    cl = store.read("clean", ["id", "title"])
    ex = rel.merge(cl, on="id")
    yes = ex[ex["id"].isin(ids)].sample(min(4, len(ids)), random_state=1)
    no = ex[~ex["id"].isin(ids)]
    no = no.sample(min(3, len(no)), random_state=1)
    rows = "".join(f"<tr><td class='{c}'>{w}</td><td>{html.escape(str(ti))}</td></tr>"
                   for c, w, ti in [("ok", "kept", x) for x in yes["title"]] + [("bad", "dropped", x) for x in no["title"]])
    steps.append(("Relevant", "Which stories matter?",
                  _flow(num(fn.get("after_near_dedup", 0)), "stories", "keep Romania-grain topics",
                        num(len(ids)), "relevant stories")
                  + f"<table class='ex'>{rows}</table>"
                  + _take(f"{len(ids) / max(len(rel), 1):.0%} of stories are about Romania's grain sector or trade.")
                  + _why("A quick keyword test removes stories without grain and Romania/Black Sea terms. The rest are "
                         "judged on whether they concern Romanian grain production, trade, logistics or policy "
                         "(with Claude when connected, otherwise transparent keyword rules).")))

    # 4 understand
    q = d.assign(q=d["date"].dt.to_period("Q").astype(str)).groupby(["q", "direction"]).size().unstack(fill_value=0)
    fig = go.Figure()
    for k, c in (("bullish", BLUE), ("bearish", RED), ("neutral", LIGHT)):
        if k in q:
            fig.add_trace(go.Bar(x=q.index, y=q[k], name={"bullish": "points up", "bearish": "points down",
                                                           "neutral": "neutral"}[k], marker_color=c))
    fig.update_layout(barmode="stack")
    figs["understand"] = _fig(style(fig, "", 280, "stories per quarter"))
    up, dn = (d["direction"] == "bullish").mean(), (d["direction"] == "bearish").mean()
    topc = d["primary_category"].value_counts()
    steps.append(("Understand", "What does each story say?",
                  _flow(num(len(d)), "relevant stories", "read: theme · up / down", f"{up:.0%} / {dn:.0%}",
                        "point to higher / lower prices")
                  + "<div class='chart' id='understand'></div>"
                  + _take(f"Most common theme: {topc.index[0]} ({topc.iloc[0] / len(d):.0%} of stories).")
                  + _why("Each story is coded for theme (production, trade, geopolitics, logistics, policy, "
                         "opportunity), commodity, and whether it points to higher prices (e.g. export ban, drought) "
                         "or lower (e.g. record harvest), with a strength from 0 to 3.")))

    # 5 sources
    tt = sis["table"]
    e = tt[tt["eligible"]].sort_values("SIS")
    fig = go.Figure(go.Bar(x=e["SIS"], y=e["source"], orientation="h", marker_color=BLUE,
                           text=e["SIS"].round(2), textposition="auto"))
    figs["sources"] = _fig(style(fig, "", 60 + 26 * len(e), xtitle="usefulness score (0–1)"))
    expl = "".join(f"<option value='{k}'>{html.escape(s)}</option>" for k, s in enumerate(e["source"][::-1]))
    expl_txt = json.dumps(list(e["explanation"][::-1]))
    steps.append(("Sources", "Which sources are worth more?",
                  _flow(num(len(tt)), "sources", "score usefulness", html.escape(e["source"].iloc[-1]), "most useful")
                  + "<div class='chart' id='sources'></div>"
                  + f"<select id='srcsel' onchange='srcExplain()'>{expl}</select><p id='srcexp' class='small'></p>"
                  + f"<script>const SRCEXP={expl_txt};</script>"
                  + _take("A source's score becomes its weight when the week's news is added up.")
                  + _why("Three criteria, each scaled 0–1 across sources: share of relevant articles, concrete facts "
                         "per article (quantities, places, events), and how often the source is first with a story. "
                         "Small sources are pulled towards the average so a few lucky articles cannot top the list.")))

    # 6 signal
    insts = eng["instruments"]
    for inst in insts:
        col = f"MSI_{config.signal_of(inst)}"
        pn = pns["W"]
        fig = go.Figure()
        if col in pn:
            fig.add_trace(go.Bar(x=pn.index, y=pn[col], name="news signal", opacity=.55,
                                 marker_color=np.where(pn[col] >= 0, BLUE, RED)))
        if inst in px:
            s = px[inst].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s, name=f"price ({unit.get(inst, '')})", yaxis="y2",
                                     line=dict(color=INK, width=1.2), connectgaps=False))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False))
        figs[f"signal_{inst}"] = _fig(style(fig, "", 320, "weekly news signal"))
    from . import signal as newsig
    w_, pw_ = newsig.weights_at(ws.outcomes)
    sev = newsig.story_events(d, w_, pw_)
    sg = sev.groupby("story")
    n_st = sg.ngroups
    s_conf = float(sg["confirm"].apply(lambda v: (v != 0).any()).mean())
    s_disp = float((sg["dispute"].sum() > 0).mean())
    s_single = float((sg["story_sources"].max() < 2).mean())
    story_html = ("<h4>One story, many versions</h4>" + _flow(num(len(sev)), "articles", "group versions", num(n_st), "stories")
                  + f"<div class='metrics'><div>Confirmed by a 2nd source<b>{s_conf:.0%}</b></div>"
                    f"<div>Disputed by a later version<b>{s_disp:.0%}</b></div><div>Single source only<b>{s_single:.0%}</b></div></div>")
    story_why = ("Articles on the same commodity and theme, each within 3 days of the previous one (14 days at "
                         "most), are versions of one story. The story is updated article by article with only what was "
                         "known that day: its signal is the source-weighted vote of all versions so far, so an agreeing "
                         "repeat adds nothing and a contradicting version pulls it back. Confirmed: a second independent "
                         "source agrees (agreement ≥ 60%). Disputed: a later version points the other way. Source weights "
                         "come from each source's record of pointing the right way over the next five trading days.")
    tabs = "".join(f"<button class='tab' onclick=\"showInst('signal','{i}',this)\">{html.escape(name(i))}</button>" for i in insts)
    steps.append(("Signal", "What did the news say each week?",
                  _flow(num(len(d)), "coded articles", "sum per week", num(len(pns["W"])), "weeks of signal")
                  + f"<div class='tabs'>{tabs}</div>"
                  + "".join(f"<div class='chart inst-signal' data-inst='{i}' id='signal_{i}'></div>" for i in insts)
                  + _take("Blue weeks: the news pointed to higher prices; red: lower. The line is the price.")
                  + story_html
                  + _why("Each week: sum over its articles of direction (+1 up, −1 down) × strength (0–3). One "
                         "number per week and commodity. " + story_why)))

    # 7 compare
    vtxt = {}
    for inst in insts:
        ev = eng["evidence"][inst]
        ll = ev["lead_lag"]
        if ll.empty:
            vtxt[inst] = f"Not enough weeks with both news and prices for {name(inst)}."
            continue
        figs[f"ll_{inst}"] = _fig(charts.lead_lag(ll), 260)
        sig = ll[(ll["p_value"] < 0.05) & (ll["lag_weeks"] > 0)]
        pos, neg = sig[sig["pearson_r"] > 0], sig[sig["pearson_r"] < 0]
        if len(pos):
            r = pos.loc[pos["pearson_r"].idxmax()]
            vtxt[inst] = (f"Yes for {name(inst)}: prices move the way the news pointed {int(r['lag_weeks'])} week(s) "
                          f"later (r = {r['pearson_r']:.2f}).")
        elif len(neg):
            r = neg.loc[neg["pearson_r"].idxmin()]
            vtxt[inst] = (f"Not as expected for {name(inst)}: {int(r['lag_weeks'])} week(s) after the news, prices tend "
                          f"to move against it (r = {r['pearson_r']:.2f}); news may come after a move that then reverses.")
        elif (ll["p_value"] < 0.05).any():
            vtxt[inst] = f"Partly for {name(inst)}: news and prices move together, but news does not lead."
        else:
            vtxt[inst] = f"No for {name(inst)}: no lag shows a link beyond chance."
    es = eng.get("event_study", {})
    if len(es.get("path", [])):
        figs["event"] = _fig(charts.event_path(es["path"]), 280)
    tabs = "".join(f"<button class='tab' onclick=\"showInst('ll','{i}',this)\">{html.escape(name(i))}</button>" for i in insts)
    steps.append(("Compare", "Does news move before prices?",
                  _flow("signal", "+ prices", "compare timing", "lead · lag", "correlation by week")
                  + (f"<p class='small bad'>Preliminary: based on the {cov:.0%} of weeks whose news collection is "
                     "complete.</p>" if cov is not None and cov < 0.999 else "")
                  + f"<div class='tabs'>{tabs}</div>"
                  + "".join(f"<div class='inst-ll' data-inst='{i}'><div class='chart' id='ll_{i}'></div>"
                            f"{_take(vtxt[i])}</div>" for i in insts)
                  + ("<h4>Prices around strong news (day 0 = publication)</h4><div class='chart' id='event'></div>"
                     if "event" in figs else "")
                  + _why("Bars right of zero: the signal this week vs. price change k weeks later — what a useful "
                         "signal needs. Left of zero: prices moved first. Red bars are significant at 5%. The lower "
                         "chart averages price changes beyond normal drift around strong news.")))

    # results are shown only for decisions tested on enough out-of-sample periods
    good = {k: v for k, v in eng["decisions"].items() if len(v["P"]) >= MIN_TEST.get(v.get("freq", "W"), 52)}
    eng = {**eng, "decisions": good}
    prelim = (f"<p class='small bad'>Preliminary: news collection is complete for {cov:.0%} of weeks; models are "
              "tested only on those weeks, so the numbers below will change when collection finishes.</p>"
              if cov is not None and cov < 0.999 else "")
    if not good:
        covw = f"{cov:.0%} of weeks" if cov is not None else "part of the period"
        steps.append(("Results", "Can it learn good decisions?",
                      _take("Not yet. News collection is still running: complete news exists for " + covw +
                            ", too few to train and test the decision models honestly. These results appear when "
                            "collection is complete.")
                      + _why("Every model is trained on the past and tested on the following periods. Weeks whose "
                             "news is still being collected are left out, because a missing week would look like a "
                             f"week without news. Results are shown once a question has at least {MIN_TEST['W']} "
                             f"weekly or {MIN_TEST['D']} daily out-of-sample tests.")))
        return _page(steps, figs, {"items": {}, "prices": {}}, label)

    # 8 learn
    st_ = engine.summary_table(eng)
    labs = st_["decision"].str.replace(" (daily)", "", regex=False) + " · " + st_["instrument"].map(name)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labs, x=st_["no_news_bal_acc"], name="without news", orientation="h", marker_color=LIGHT))
    fig.add_trace(go.Bar(y=labs, x=st_["bal_acc"], name="with news", orientation="h", marker_color=BLUE))
    fig.add_trace(go.Scatter(y=labs, x=st_["chance"], mode="markers", name="chance",
                             marker=dict(symbol="line-ns", size=16, line=dict(width=2, color=INK))))
    fig.update_yaxes(autorange="reversed")
    figs["learn"] = _fig(style(fig, "", 80 + 28 * len(st_), xtitle="balanced accuracy (black tick = chance)"))
    st_ = _with_compact(st_, eng)
    helps = (st_["q_logloss"] < 0.05) & (st_["logloss_gain"] > 0)
    nyes = int(helps.sum())
    # primary evidence: does adding news lower the compact model's log-loss vs its no-news twin?
    gain = st_["logloss_gain"].astype(float)
    fig = go.Figure(go.Bar(y=labs, x=gain, orientation="h", showlegend=False,
                           marker_color=[BLUE if h else LIGHT for h in helps],
                           text=[("" if pd.isna(q) else f"q = {q:.2f}") for q in st_["q_logloss"]],
                           textposition="outside", cliponaxis=False))
    fig.add_vline(x=0, line_color=INK, line_width=1)
    fig.update_yaxes(autorange="reversed")
    span = float(np.nanmax(np.abs(gain))) if gain.notna().any() else 0.05
    fig.update_xaxes(range=[-span * 1.5, span * 1.5])
    figs["evidence"] = _fig(style(fig, "", 80 + 28 * len(st_),
                                  xtitle="news gain: lower log-loss with news than the same model without (blue: q < 0.05)"))
    fig = go.Figure(go.Bar(y=labs, x=st_["confident_accuracy"], orientation="h", marker_color=BLUE, showlegend=False,
                           text=[(f"{a:.0%} · {c:.0%} of dates" if pd.notna(a) else "no confident calls")
                                 for a, c in zip(st_["confident_accuracy"], st_["confident_share"])],
                           textposition="outside"))
    fig.add_trace(go.Scatter(y=labs, x=st_["chance"], mode="markers", showlegend=False,
                             marker=dict(symbol="line-ns", size=16, line=dict(width=2, color=INK))))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 1.1])
    figs["conf"] = _fig(style(fig, "", 80 + 28 * len(st_), xtitle="share of confident calls that were right"))
    g = [("Prices & season only", st_["price_core_bal_acc"].mean(), LIGHT), ("News only", st_["news_only_bal_acc"].mean(), BLUE),
         ("News + prices & season", st_["compact_bal_acc"].mean(), INK)]
    fig = go.Figure(go.Bar(x=[v for _, v, _ in g], y=[k for k, _, _ in g], orientation="h", marker_color=[c for *_, c in g],
                           text=[f"{v:.3f}" for _, v, _ in g], textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0.3, max(0.75, max(v for _, v, _ in g) + .05)])
    figs["groups"] = _fig(style(fig, "", 190, xtitle="average balanced accuracy, all decisions (same compact model)"))
    shortn = {x.name for x in load_all() if x.outcome == "return" and
              ((x.freq == "D" and x.horizon <= 10) or (x.freq == "W" and x.horizon <= 2))}
    sh = st_[st_["decision"].isin(shortn)]
    sh = sh[sh["confident_accuracy"].notna()]
    wc = sh["confident_share"] * sh["n"]
    conf_txt = (f"Short-horizon decisions: when confident it was right {float((sh['confident_accuracy'] * wc).sum() / wc.sum()):.0%} "
                f"of the time ({float(wc.sum() / sh['n'].sum()):.0%} of dates).") if len(sh) else ""
    steps.append(("Learn", "Can it learn good decisions?",
                  _flow(num(len(st_)), "decision questions", "learn past → test future", f"{nyes} / {len(st_)}",
                        "where news clearly helps")
                  + prelim
                  + "<h4>Does news improve the forecasts?</h4><div class='chart' id='evidence'></div>"
                  + _take(f"News gave a clear, non-random gain in {nyes} of {len(st_)} cases: the same model forecast "
                          "the outcome better with the news than without it.")
                  + "<h4>How often is the chosen option right?</h4><div class='chart' id='learn'></div>"
                  + "<h4>When it is confident, how often is it right?</h4><div class='chart' id='conf'></div>"
                  + (_take(conf_txt) if conf_txt else "")
                  + "<h4>What does the answer rest on?</h4><div class='chart' id='groups'></div>"
                  + _why("Every question has two or three options (e.g. sell, wait, buy), each right when the price "
                         "then moves in its band; one model chooses among them. Chance is 1 / number of options. "
                         "A call is 'confident' when the chosen option leads the next one by at least 20 points (fixed in "
                         "advance). Inputs come in three groups: the news signal (sources weighted by their track "
                         "record up to that date), price history and the time of year; 'news only' and 'prices & "
                         "season only' are the same model given one group. "
                         "Each decision is a yes/no question checked against what the price did next. Models learn "
                         "from the past only and are tested on the following months, moving forward in time. "
                         "Balanced accuracy averages the hit rate over the options, so always giving the same answer "
                         "scores the chance level. 'Clear gain' (the main test): one compact model fixed in advance — "
                         "the news signal and its recent history plus a few price and season controls — is compared "
                         "with exactly the same model without the news, on the same test dates. The score is log-loss, "
                         "which rewards giving high probability to what then happened; it is far steadier than the hit "
                         "rate of the top option. Gain > 0: the forecasts are better with news. 'Clear': the "
                         "probability of luck, corrected for testing many cases (Benjamini–Hochberg), is below 5%. "
                         "The test was checked on synthetic data with a planted news effect (found) and with news "
                         "shifted by half a year (not found).")))

    # 9 ask (precomputed replays)
    decs = {x.key: x for x in load_all()}
    ask = {"items": {}, "prices": {}}
    five = {}
    for (dk, inst), item in eng["decisions"].items():
        dec = decs.get(dk)
        if dec is None:
            continue
        r = replay.run(dec, inst, pd.Timestamp(cutoff), d, pns[dec.freq], returns(p, dec.freq), p, item["best_model"],
                       msi_w=ws.msi(dec.freq, inst, cutoff))
        if "error" in r:
            pn_ = pns[dec.freq]
            mid = pn_.index[pn_["MSI_all"].notna()]          # periods with complete news
            c2 = mid[int(len(mid) * .5)]
            r = replay.run(dec, inst, c2, d, pns[dec.freq], returns(p, dec.freq), p,
                           item["best_model"], msi_w=ws.msi(dec.freq, inst, c2))
            if "error" in r:
                continue
        rows = r["rows"]
        if dk == "five_day":
            five[inst] = r
        nh = 3 if dec.freq == "W" else 2
        ask["items"][f"{dk}|{inst}"] = {
            "question": dec.question, "inst": inst, "iname": name(inst), "opts": dec.options, "bands": dec.bands(),
            "cols": _option_colors(dec),
            "exact": bool(r.get("reasons_exact", True)), "freq": dec.freq, "horizon": dec.horizon,
            "outcome": dec.outcome, "cutoff": f"{r['cutoff']:%Y-%m-%d}", "train_start": f"{r['train_start']:%Y-%m-%d}",
            "hit": r["hit"], "hit_conf": None if pd.isna(r["hit_confident"]) else r["hit_confident"],
            "n_conf": int(r["rows"]["confident"].sum()), "hit_price": r["hit_price_only"], "hit_major": r["hit_majority"],
            "verdict": replay.verdict(r), "usual": r["usual_option"], "unit": unit.get(inst, ""),
            "path": ({k: (None if pd.isna(r[k]) else round(float(r[k]), 4)) for k in
                      ("window", "n_path", "hit_path", "hit_path_price", "hit_path_usual", "pay", "pay_price", "pay_usual", "pay_p")}
                     if "window" in r else None),
            "rows": [{"t": f"{x.period:%Y-%m-%d}", "rec": x.recommendation, "conf": round(float(x.confidence), 3),
                      "out": round(float(x.outcome), 2), "ok": bool(x.correct), "n": int(x.n_articles),
                      "h": [[ti, di, pu] for ti, di, pu in x.headlines[:nh]],
                      "p": [round(v, 3) for v in x.probs], "a": int(x.answer), "ru": int(x.runner_up),
                      "y": int(x.y), "cf": bool(x.confident), "r": x.reasons, "g": x.groups,
                      **({"y2": int(x.y_path), "pm": round(float(x.path_move), 2), "pay": round(float(x.pay), 2)}
                         if "y_path" in rows and x.y_path >= 0 else {})} for x in rows.itertuples()]}
    for inst in insts:
        s = px[inst].dropna()
        ask["prices"][inst] = {"t": [f"{v:%Y-%m-%d}" for v in s.index], "y": [round(float(v), 4) for v in s.values]}
    qs, qinst = {}, {}
    for k, v in ask["items"].items():
        dk, inst = k.split("|", 1)
        qs.setdefault(dk, v["question"])
        qinst.setdefault(dk, []).append([inst, v["iname"]])
    ask["questions"] = [[dk, q, qinst[dk]] for dk, q in qs.items()]
    qopts = "".join(f"<option value='{dk}'>{html.escape(q)}</option>" for dk, q in qs.items())
    steps.append(("Ask", "Would it have advised you well?",
                  prelim + "<p class='small'>The system learned from the data up to the cutoff only, then was frozen. "
                  "Pick a decision and a commodity: the chart shows what it would have told you to do at every later "
                  "date, and whether that advice turned out right.</p>"
                  "<div class='picker'><label>Decision<select id='qd' onchange='askPick()'>" + qopts + "</select></label>"
                  "<label>Commodity<select id='qi' onchange='askInit()'></select></label></div>"
                  "<div id='choice'></div>"
                  "<h4>What it advised, date by date</h4><div id='tlhead'></div>"
                  "<div class='chart' id='asktl'></div>"
                  "<p class='small'>Top: the price, with each stretch shaded in the colour of the advice given then. "
                  "Bottom: the advice itself (faded = not confident) and whether it was right, judged over the weeks after it: "
                  "● right, ○ right later (wrong at the deadline, right over the following weeks), ⊗ right only briefly, ✕ wrong. "
                  "Click any date to open it below.</p>"
                  "<div id='trust'></div>"
                  "<h4>One date up close</h4>"
                  "<div class='stepper'><button onclick='askMove(-1)' aria-label='previous date'>◀</button><input id='slider' "
                  "type='range' min='0' max='0' value='0' oninput='askShow()' aria-label='date'><button onclick='askMove(1)' "
                  "aria-label='next date'>▶</button></div>"
                  "<div id='ask'></div><div class='chart' id='askpath'></div>"
                  "<div class='two'><div><div class='card'><div class='h'>Why this advice</div><div id='askwhyhead'></div>"
                  "<div class='chart' id='askwhy'></div><div id='askwhynote'></div></div></div>"
                  "<div id='asknews'></div></div>"
                  "<h4>Its record after the cutoff</h4><div class='chart' id='askscore'></div><div id='score'></div>"
                  "<div id='verdict'></div>"
                  + _why("The model learns once from the data before the cutoff (the last periods are left out because "
                         "their outcome was not known yet). It is then frozen and asked at every later date, seeing "
                         "only news and prices up to that date. 'Prices & season' is the same model without news; "
                         "'usual answer' always gives the most common answer while learning.")))

    # 10 result: what was found, how sure, and what it changes
    from . import effect
    covd = pns["D"]["MSI_all"].notna() if "MSI_all" in pns["D"] else None
    R = effect.report(sev, p, engine.daily_instruments(p, insts), five, decs["five_day"].K if "five_day" in decs else 3, st_,
                      covered=covd)
    ew, ag = R["early"], R["agility_summary"]
    outc = {x.key: x.outcome for x in decs.values()}
    ev = st_[["decision", "key", "instrument", "logloss_gain", "q_logloss"]].copy()
    ev["kind"] = ev["key"].map(outc).fillna("return")
    plf = config.ds_dir() / "placebo.csv"
    pl = pd.read_csv(plf) if plf.exists() else None
    if pl is not None:
        ev = ev.merge(pl[["key", "instrument", "p", "gain_placebo", "p_placebo"]], on=["key", "instrument"], how="left")
    for c in ("p", "gain_placebo", "p_placebo"):
        if c not in ev:
            ev[c] = np.nan

    def _verdict(r) -> str:
        g, q, pp, gp = r.logloss_gain, r.q_logloss, r.p_placebo, r.gain_placebo
        if pd.isna(g) or g <= 0:
            return "none"
        fake = pd.notna(pp) and pp < 0.05 and gp > 0           # the shifted news "works" too: not news
        if pd.notna(q) and q < 0.05:
            return "placebo" if fake else "credible"
        if pd.notna(r.p) and r.p < 0.05 and pd.notna(q) and q < 0.2 and not fake:
            return "suggestive"
        return "none"
    ev["verdict"] = [_verdict(r) for r in ev.itertuples()]
    has_pl = ev["gain_placebo"].notna().any()
    dirn, vol = ev[ev["kind"] == "return"], ev[ev["kind"] != "return"]
    d_ok = int((dirn["verdict"] == "credible").sum())
    d_weak = int((dirn["verdict"] == "suggestive").sum())
    v_cred = [name(i) for i in vol.loc[vol["verdict"] == "credible", "instrument"]]
    v_sugg = [name(i) for i in vol.loc[vol["verdict"] == "suggestive", "instrument"]]
    v_fake = [name(i) for i in vol.loc[vol["verdict"] == "placebo", "instrument"]]
    lst = lambda xs: ", ".join(xs[:-1]) + (" and " if len(xs) > 1 else "") + xs[-1] if xs else ""  # noqa: E731
    lift = ew["came_true"] / ew["chance"] if len(ew["moves"]) and ew.get("chance") else np.nan

    def _card(icon, cls, q, a, ev_txt) -> str:
        return (f"<div class='ans {cls}'><div class='q'>{q}</div><div class='a'><span class='ic'>{icon}</span>{a}</div>"
                f"<div class='small'>{ev_txt}</div></div>")
    cards = [_card("✗", "no", "Which way will prices go?", "News does not help",
                   f"{d_ok} of {len(dirn)} buy/sell/store questions improved clearly with news"
                   + (f"; {d_weak} {'shows' if d_weak == 1 else 'show'} only a weak sign." if d_weak else ".")
                   if d_ok == 0 else f"Only {d_ok} of {len(dirn)} buy/sell/store questions improved with news.")]
    if v_cred or v_sugg:
        cards.append(_card("✓", "yes", "Will prices swing hard?", "News helps, for " + lst(v_cred or v_sugg),
                           (f"Clear gain for {lst(v_cred)}" if v_cred else "") + (f"; a weaker sign for {lst(v_sugg)}" if v_sugg else "")
                           + (f". {lst(v_fake)}: not news (the placebo fires too)." if v_fake else ".")))
    else:
        cards.append(_card("✗", "no", "Will prices swing hard?", "No clear help", "No volatility question improved beyond chance."))
    if pd.notna(lift):
        cards.append(_card("~" if lift < 2 else "✓", "part" if lift < 2 else "yes", "Does strong news come before big moves?",
                           f"{ew['came_true']:.0%} of strong stories did, {lift:.1f}× chance",
                           f"Chance level is {ew['chance']:.0%}. But some news comes before most moves in both directions "
                           f"(right way {ew['coverage']:.0%}, wrong way {ew['wrong_way_coverage']:.0%}), so 'there was "
                           "news' alone is no warning."))
    body = prelim + "<h4>The answer in one screen</h4><div class='answers'>" + "".join(cards) + "</div>"

    # evidence: every question x commodity, real news vs the same news shifted half a year
    if ev["logloss_gain"].notna().any():
        ev = ev.iloc[::-1]
        labs_ev = (ev["decision"].str.replace(" (daily)", "", regex=False) + " · " + ev["instrument"].map(name)).tolist()
        mark = {"credible": "✓ news effect", "suggestive": "~ weak sign", "placebo": "✗ placebo fires too", "none": ""}
        fig = go.Figure()
        if has_pl:
            for y, a_, b_ in zip(labs_ev, ev["logloss_gain"], ev["gain_placebo"]):
                fig.add_trace(go.Scatter(x=[a_, b_], y=[y, y], mode="lines", line=dict(color=LIGHT, width=2),
                                         hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=ev["gain_placebo"], y=labs_ev, mode="markers", name="news shifted half a year (placebo)",
                                     marker=dict(size=9, color="white", line=dict(color=GREY, width=1.5)),
                                     hovertemplate="%{y}<br>placebo gain %{x:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=ev["logloss_gain"], y=labs_ev, mode="markers", name="real news",
                                 marker=dict(size=10, color=[BLUE if v in ("credible", "suggestive") else "#8fa9c4" for v in ev["verdict"]],
                                             line=dict(color="white", width=1)),
                                 text=[("" if pd.isna(q) else f"q = {q:.3f}") for q in ev["q_logloss"]],
                                 hovertemplate="%{y}<br>gain %{x:.3f} · %{text}<extra></extra>"))
        xmax = float(np.nanmax(np.abs(ev[["logloss_gain", "gain_placebo"]].to_numpy(float))))
        for y, v, g_ in zip(labs_ev, ev["verdict"], ev["logloss_gain"]):
            if mark[v]:
                fig.add_annotation(x=xmax * 1.15, y=y, text=mark[v], showarrow=False, xanchor="left",
                                   font=dict(size=11, color=INK))
        fig.add_vline(x=0, line_color=INK, line_width=1)
        fig.update_xaxes(range=[-xmax * 1.15, xmax * 1.9], zeroline=False)
        style(fig, "", 120 + 21 * len(ev), xtitle="news gain (better forecasts with news than without; right of the line = helps)")
        figs["proof"] = _fig(fig, lay=dict(hovermode="closest", legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0),
                                           margin=dict(l=50, r=10, t=40, b=45)))
        body += ("<h4>1 · The evidence, question by question</h4>"
                 "<p class='small'>Each row is one decision for one commodity, tested on dates the model had not seen. "
                 "A dot right of the line means forecasts were better with news. "
                 + ("The open circle is the same test with the news moved half a year out of line with prices: a real "
                    "news effect must vanish there. " if has_pl else "")
                 + "Only rows marked ✓ pass both the significance test and the placebo.</p>"
                 + "<div class='chart' id='proof'></div>")

    # judged like a trader: the whole price path after each call, and what following it gained
    trade_txt = ""
    prow_ = [{"q": v["question"], "inst": v["iname"], "hit": v["hit"], "hit_price": v["hit_price"], **v["path"]}
             for v in ask["items"].values() if v.get("path")]
    if prow_:
        T = pd.DataFrame(prow_)
        agg = T.groupby("q", sort=False)[["hit", "hit_path", "hit_path_price", "pay", "pay_price", "pay_usual"]].mean()
        fig = go.Figure()
        for col, nm, c in (("pay_usual", "always the usual answer", LIGHT), ("pay_price", "prices & season, no news", GREY),
                           ("pay", "with news", BLUE)):
            fig.add_trace(go.Bar(y=agg.index, x=agg[col], name=nm, orientation="h", marker_color=c,
                                 text=[f"{v:+.2f}%" for v in agg[col]], textposition="outside", cliponaxis=False,
                                 hovertemplate="%{y}: %{x:+.2f}% per call (" + nm + ")<extra></extra>"))
        fig.add_vline(x=0, line_color=INK, line_width=1)
        mxp = float(np.nanmax(np.abs(agg[["pay", "pay_price", "pay_usual"]].to_numpy(float)))) * 1.6 or 1
        fig.update_xaxes(range=[-mxp, mxp], ticksuffix="%")
        fig.update_yaxes(autorange="reversed")
        style(fig, "", 120 + 70 * len(agg), xtitle="average gain per call versus waiting (% of the price)")
        figs["trade"] = _fig(fig, lay=dict(barmode="group", hovermode="closest", bargap=.25,
                                           legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, traceorder="reversed"),
                                           margin=dict(l=50, r=10, t=40, b=45)))
        # every decision x commodity case counts once (the daily question has five times more calls)
        m_hit, m_path, m_pay, m_pp = (float(T[c].mean()) for c in ("hit", "hit_path", "pay", "pay_price"))
        n_ahead = int((T["pay"] > T["pay_price"]).sum())
        from .model import benjamini_hochberg
        ok_p = T["pay_p"].notna()
        T.loc[ok_p, "pay_q"] = benjamini_hochberg(T.loc[ok_p, "pay_p"].reset_index(drop=True)).values
        n_raw = int(((T["pay"] > T["pay_price"]) & (T["pay_p"] < 0.05)).sum())
        n_clear = int(((T["pay"] > T["pay_price"]) & (T["pay_q"] < 0.05)).sum())
        n_worse = int(((T["pay"] < T["pay_price"]) & (T["pay_p"] > 0.95)).sum())
        q_min = float(T["pay_q"].min()) if ok_p.any() else float("nan")
        trade_txt = (f"Judged like a trader, following the advice with news gained {m_pay:+.2f}% of the price per call "
                     f"against {m_pp:+.2f}% with prices alone.")
        body += ("<h4>2 · Judged like a trader</h4>"
                 "<p class='small'>A call is not judged on one day only. A 'sell' followed by a small rise and then a "
                 "steep fall was a good sale, so each call is also judged over the weeks after it (twice its horizon, "
                 "at least four weeks), using the average price: what selling or buying evenly over that time would "
                 "get. The rule is symmetric: a call right for a few days that the market then turns against counts "
                 "as wrong. Gain per call: the average price move over that window in the direction of the advice, "
                 "versus waiting.</p>"
                 f"<div class='metrics'><div>Right at the deadline<b>{m_hit:.0%}</b></div>"
                 f"<div>Right over the following weeks<b>{m_path:.0%}</b></div>"
                 f"<div>Gain per call, with news<b>{m_pay:+.2f}%</b></div><div>…prices alone<b>{m_pp:+.2f}%</b></div></div>"
                 "<div class='chart' id='trade'></div>"
                 + _take(f"Judging over the whole path changes the hit rate only a little ({m_hit:.0%} → {m_path:.0%}): "
                         "calls rescued by a later move are about as many as calls a later move overturns. In money, news "
                         f"added {m_pay - m_pp:+.2f} points per call over prices alone (average of the {len(T)} cases) and was ahead "
                         f"in {n_ahead} of them. It was ahead at the 5% level in {n_raw} of "
                         f"{len(T)} decision × commodity cases (about {0.05 * len(T):.0f} expected by luck) and behind in "
                         f"{n_worse}; after correcting for testing {len(T)} cases at once, "
                         + (f"{n_clear} remain clear." if n_clear else f"none is proven on its own (lowest q = {q_min:.2f}).")
                         + " A consistent hint that news helps when calls are judged in money over weeks, not yet proof. "
                         "Replays after the cutoff only; no transaction or storage costs."))
    if len(ew["moves"]):
        by = ew["by_category"].dropna(subset=["came_true"]).sort_values("came_true")
        if len(by):
            fig = go.Figure(go.Bar(x=by["came_true"], y=by["category"], orientation="h", marker_color=BLUE, showlegend=False,
                                   text=[f"{c:.0%} · {c / ew['chance']:.1f}× chance · {l:.1f} days ahead" if pd.notna(l) else f"{c:.0%}"
                                         for c, l in zip(by["came_true"], by["mean_lead_days"])],
                                   textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{x:.0%} of strong stories followed by a big move their way<extra></extra>"))
            fig.add_vline(x=ew["chance"], line_dash="dot", line_color=INK, line_width=1,
                          annotation_text=f"chance {ew['chance']:.0%}", annotation_position="top")
            fig.update_xaxes(range=[0, float(by["came_true"].max()) * 2.1], tickformat=".0%")
            style(fig, "", 100 + 34 * len(by),
                  xtitle=f"strong stories followed by a big move their way within {effect.MOVE_DAYS} trading days")
            figs["alarm"] = _fig(fig, lay=dict(margin=dict(l=50, r=10, t=35, b=45), hovermode="closest"))
        body += ("<h4>3 · Is a strong story an alarm?</h4>"
                 f"<div class='metrics'><div>Strong stories that came true<b>{ew['came_true']:.0%}</b></div>"
                 f"<div>By chance<b>{ew['chance']:.0%}</b></div>"
                 f"<div>Typical head start<b>{ew['median_lead']:.0f} trading days</b></div></div>"
                 + ("<div class='chart' id='alarm'></div>" if len(by) else "")
                 + _take(f"A strong story is a real but noisy alarm: about {ew['came_true']:.0%} were followed by a big "
                         f"move their way ({lift:.1f}× the chance level), typically {ew['median_lead']:.0f} trading days "
                         f"before the market showed it. Most alarms ({1 - ew['came_true']:.0%}) do not come true, so they "
                         "call for a closer look and smaller risks, not for a trade."))
    if ag:
        C = R["agility_curve"]
        fig = go.Figure()
        fig.add_vrect(x0=-10.5, x1=-0.5, fillcolor="#f2f2f0", line_width=0, layer="below",
                      annotation_text="before the market showed the move", annotation_position="top left",
                      annotation_font=dict(size=11, color=GREY))
        fig.add_trace(go.Scatter(x=C["day"], y=C["news"], name="with news", line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=C["day"], y=C["no_news"], name="without news", line=dict(color=GREY, width=2, dash="dot")))
        fig.add_hline(y=.75, line_dash="dot", line_color=INK, line_width=1, annotation_text="reliable (75%)",
                      annotation_position="top right")
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        figs["agility"] = _fig(style(fig, "", 260, "share giving the right option",
                                     xtitle="trading days from the day the market showed the move"))
        gain_days = ag["agility_gain"]
        body += ("<h4>4 · Does it let you act earlier?</h4>"
                 f"<div class='metrics'><div>Days gained<b>{gain_days:+d}</b></div>"
                 f"<div>Moves called earlier<b>{ag['earlier']:.0%}</b></div><div>…later<b>{ag['later']:.0%}</b></div></div>"
                 + "<div class='chart' id='agility'></div>"
                 + _take(("Not for buy/sell timing: with news the five-day decision is not right earlier than without "
                          f"(right before the market {ag['right_before_news']:.0%} with news, {ag['right_before_no_news']:.0%} "
                          "without). The head start from news shows up in risk, not in direction.")
                         if gain_days <= 0 else
                         f"With news the five-day decision becomes reliable {gain_days} day(s) earlier than without."))

    # impact: what a Romanian grain business can do with this
    acts = []
    if v_cred or v_sugg:
        acts.append(("Do", "Plan for risk from the news",
                     f"When news on {lst(v_cred + v_sugg)} picks up, expect bigger price swings in the next weeks: book "
                     "freight early, widen offer margins, check hedge sizes and credit limits. This is where the news "
                     "measurably improved forecasts and survived the placebo."))
    if pd.notna(lift) and lift > 1.5:
        acts.append(("Do", "Read strong trade and policy stories as alarms",
                     f"About {ew['came_true']:.0%} were followed by a big move their way within two weeks, {lift:.1f}× "
                     "chance. Use them to review open positions early, not to trade on them."))
    if d_ok == 0:
        acts.append(("Don't", "Time buying and selling on headlines",
                     f"None of the {len(dirn)} direction questions (sell/wait/buy, hedge, store) improved clearly with news. "
                     "Prices and the time of year carried the useful information. " + trade_txt))
    acts.append(("Keep", "A system that reruns itself",
                 f"Crawlers for {a_sites} news sites, cleaning, relevance, extraction and honest walk-forward tests with a "
                 "placebo: rerun them on new months and the answers update, with the same safeguards."))
    body += ("<h4>5 · What it changes for a grain business</h4><div class='impact'>"
             + "".join(f"<div class='imp {k.lower().replace(chr(39), '')}'><div class='tag'>{k}</div><b>{html.escape(t)}</b>"
                       f"<div class='small'>{html.escape(x)}</div></div>" for k, t, x in acts) + "</div>")
    body += (_flow(num(n_art), f"articles from {a_sites} sites, Feb 2022 – Dec 2026" if crawl else "articles",
                   "read, cleaned, tested on", f"{len(ev)}", "decision × commodity cases, each against a no-news twin")
             + "<p class='small'><b>Limits.</b> About 120 test weeks per question; news is read with word lists "
               "(direction right about 60% of the time on checks), not a language model; Reuters and ProQuest "
               "archives are not in the panel. A stronger reader and those sources are the two most likely ways to "
               "raise the effect. Out-of-sample estimates, not trading advice.</p>")
    body += _why(f"News gain: how much the log-loss of the forecast falls when news is added to the same compact "
                 "model of prices and season; significance by block bootstrap with Benjamini-Hochberg correction (q). "
                 "Placebo: the identical test with the news shifted 26 weeks (130 trading days) out of line with prices. "
                 "✓ needs q < 0.05 and no placebo effect; ~ means p < 0.05 before correction. "
                 f"Big move: a change over {effect.MOVE_DAYS} trading days in the largest {100 - effect.MOVE_PCT}% for "
                 "that commodity; a strong story 'comes true' when a big move its way follows within that window; the "
                 "chance level is the same share for random dates. Agility uses the five-day decision after the cutoff "
                 "only (model frozen). Measurements on past data, not guarantees.")
    steps.append(("Result", "What did we find, and what does it change?", body))

    return _page(steps, figs, ask, label)


def _page(steps, figs, ask, label) -> Path:
    OUT.mkdir(exist_ok=True)
    page = _TEMPLATE.replace("__STEPS__", json.dumps([[a, b] for a, b, _ in steps])).replace(
        "__BODY__", "".join(f"<section class='step' id='s{k}'><div class='stepno'>Step {k + 1} of {len(steps)}</div>"
                            f"<h2>{q}</h2>{body}</section>" for k, (_, q, body) in enumerate(steps))).replace(
        "__FIGS__", json.dumps(figs)).replace("__ASK__", json.dumps(ask)).replace("__DATA__", html.escape(label))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    return OUT / "index.html"


_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grain news → market decisions</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{font-family:Georgia,'Times New Roman',serif;color:#222;margin:0;background:#fff;overflow-x:hidden}
.chart{width:100%;max-width:100%}
main{max-width:880px;margin:0 auto;padding:1.4rem 1rem 3rem}
.title{font-size:1.25rem}.sub{color:#8a8a8a;font-size:.85rem;margin-bottom:.8rem}
nav{display:flex;flex-wrap:wrap;gap:0;border:1px solid #d9d9d9;border-radius:6px;overflow:hidden}
nav button{flex:1 1 auto;border:0;border-right:1px solid #e6e6e6;background:#fff;padding:.45rem .6rem;font:inherit;font-size:.9rem;cursor:pointer}
nav button.on{background:#eaf0f7;color:#1f4e79}
.bar{height:4px;background:#eee;margin:.6rem 0 1rem}.bar div{height:4px;background:#1f4e79;transition:width .2s}
.stepno{color:#8a8a8a;font-size:.75rem;letter-spacing:.06em;text-transform:uppercase}
h2{font-weight:400;font-size:1.55rem;margin:.1rem 0 .6rem}h4{font-weight:400;margin:1.2rem 0 .2rem}
section.step{display:none}section.step.on{display:block}
.flow{display:flex;gap:.5rem;flex-wrap:wrap;margin:.4rem 0 1rem}
.fbox{flex:1 1 140px;border:1px solid #d9d9d9;border-radius:4px;padding:.55rem .8rem}.fbox.out{border-color:#1f4e79;background:#f4f7fb}
.fnum{font-size:1.45rem}.flab{color:#6b6b6b;font-size:.82rem}
.fverb{align-self:center;color:#1f4e79;font-size:.85rem}.fverb:before{content:"→ "}.fverb:after{content:" →"}
.take{border-left:3px solid #1f4e79;padding:.25rem .8rem;margin:.4rem 0 1rem}
details{border:1px solid #e3e3e3;border-radius:4px;padding:.45rem .8rem;margin:.6rem 0}summary{cursor:pointer}
details div{color:#444;font-size:.92rem;margin-top:.4rem;line-height:1.5}
.small{color:#555;font-size:.9rem}.ok{color:#2e6b30}.bad{color:#9e2a2b}
table.ex{border-collapse:collapse;width:100%;font-size:.92rem;margin:.4rem 0}table.ex td{border-bottom:1px solid #eee;padding:.3rem .4rem;vertical-align:top}
select,input[type=range]{font:inherit;width:100%;margin:.3rem 0;padding:.3rem}
.tabs{margin:.2rem 0}.tab{font:inherit;border:1px solid #d9d9d9;background:#fff;padding:.25rem .7rem;border-radius:4px;margin-right:.3rem;cursor:pointer}.tab.on{border-color:#1f4e79;color:#1f4e79}
.stepper{display:flex;gap:.4rem;align-items:center}.stepper button{font:inherit;border:1px solid #d9d9d9;background:#fff;border-radius:4px;padding:.3rem .8rem;cursor:pointer}
.card{border:1px solid #d9d9d9;border-radius:4px;padding:.6rem .8rem;margin:.5rem 0}.card .h{font-size:.72rem;color:#8a8a8a;text-transform:uppercase;letter-spacing:.05em}
.big{font-size:1.2rem;margin:.2rem 0}.metrics{display:flex;gap:.5rem;flex-wrap:wrap}.metrics div{flex:1 1 120px;border:1px solid #e3e3e3;border-radius:4px;padding:.4rem .7rem}
.choice{display:flex;gap:.5rem;flex-wrap:wrap;margin:.6rem 0}.choice div{flex:1 1 150px;border:1px solid #e3e3e3;border-top:3px solid;border-radius:3px;padding:.45rem .6rem}.choice span{display:block;font-size:.8rem;color:#8a8a8a}
.vs{display:flex;height:26px;border-radius:3px;overflow:hidden;margin:.4rem 0 .2rem;font-size:.8rem;color:#fff;line-height:26px}.vs div{padding:0 .5rem;white-space:nowrap;overflow:hidden}
.metrics b{display:block;font-size:1.3rem;font-weight:400}
.navb{display:flex;justify-content:space-between;margin-top:1.4rem}.navb button{font:inherit;border:1px solid #1f4e79;background:#fff;color:#1f4e79;border-radius:4px;padding:.5rem 1rem;cursor:pointer}
.navb button.primary{background:#1f4e79;color:#fff}
footer{color:#8a8a8a;font-size:.8rem;margin-top:2rem}
.answers{display:grid;grid-template-columns:repeat(3,1fr);gap:.6rem;margin:.4rem 0 1rem}@media(max-width:760px){.answers{grid-template-columns:1fr}}
.ans{border:1px solid #d9d9d9;border-top:4px solid #8a8a8a;border-radius:4px;padding:.55rem .75rem}.ans.yes{border-top-color:#2e6b30}.ans.no{border-top-color:#9e2a2b}.ans.part{border-top-color:#b07a00}
.ans .q{font-size:.75rem;color:#6b6b6b;text-transform:uppercase;letter-spacing:.04em}.ans .a{font-size:1.1rem;margin:.25rem 0}.ans .ic{display:inline-block;width:1.3em;font-weight:700}
.ans.yes .ic{color:#2e6b30}.ans.no .ic{color:#9e2a2b}.ans.part .ic{color:#b07a00}
.impact{display:grid;grid-template-columns:1fr 1fr;gap:.6rem;margin:.4rem 0 1rem}@media(max-width:760px){.impact{grid-template-columns:1fr}}
.imp{border:1px solid #e3e3e3;border-radius:4px;padding:.55rem .75rem}.imp .tag{display:inline-block;font-size:.7rem;text-transform:uppercase;letter-spacing:.06em;border-radius:10px;padding:.05rem .55rem;margin-bottom:.25rem;color:#fff;background:#1f4e79}
.imp.dont .tag{background:#9e2a2b}.imp.keep .tag{background:#6b6b6b}.imp.do .tag{background:#2e6b30}
.picker{display:flex;gap:.6rem;flex-wrap:wrap;margin:.4rem 0}.picker label{flex:1 1 220px;font-size:.78rem;color:#6b6b6b;text-transform:uppercase;letter-spacing:.04em}.picker select{text-transform:none;letter-spacing:0;color:#222;font-size:1rem}
.two{display:grid;grid-template-columns:1fr 1fr;gap:.6rem;align-items:start}.two .card{margin:.3rem 0}@media(max-width:760px){.two{grid-template-columns:1fr}}
.chip{display:inline-block;width:.75em;height:.75em;border-radius:2px;margin-right:.3em;vertical-align:baseline}
.badge{font-size:.72rem;border:1px solid #1f4e79;color:#1f4e79;border-radius:10px;padding:.05rem .5rem;vertical-align:middle;margin-left:.3rem}.badge.low{border-color:#bbb;color:#6b6b6b}
.res{font-size:1.2rem}.bottom{border:1px solid #1f4e79;background:#f4f7fb;border-radius:4px;padding:.55rem .8rem;margin:.5rem 0}.bottom .h{font-size:.72rem;color:#1f4e79;text-transform:uppercase;letter-spacing:.05em}
.minibar{display:inline-block;height:.6em;background:#1f4e79;border-radius:0 2px 2px 0;vertical-align:middle}table.trust tr.th td{color:#8a8a8a;font-size:.78rem}
.nw{margin:.25rem 0}.dir{display:inline-block;min-width:6.2em;font-size:.78rem;color:#6b6b6b}
@media(max-width:640px){h2{font-size:1.25rem}.fverb{flex-basis:100%;text-align:center}.fverb:before{content:"↓ "}.fverb:after{content:""}nav button{font-size:.8rem;padding:.4rem .4rem}}
</style></head><body><main>
<div class="title">Grain news → market decisions</div>
<div class="sub">Romania's grain trade · does the news help decide? · data: __DATA__</div>
<nav id="nav"></nav><div class="bar"><div id="bar"></div></div>
__BODY__
<div class="navb"><button id="back" onclick="go(cur-1)">←</button><button id="next" class="primary" onclick="go(cur+1)">Next →</button></div>
<footer>Research prototype · ASE Bucharest · results are out-of-sample estimates, not trading advice.</footer>
</main>
<script>
const STEPS=__STEPS__, FIGS=__FIGS__, ASK=__ASK__; let cur=0; const drawn={};
const CFG={displayModeBar:false,responsive:true};
function draw(id){if(drawn[id]||!FIGS[id])return;const el=document.getElementById(id);if(!el||el.offsetParent===null)return;
 Plotly.newPlot(el,FIGS[id].data,FIGS[id].layout,CFG);drawn[id]=1}
function drawVisible(){document.querySelectorAll('section.on .chart').forEach(e=>draw(e.id))}
function go(k){if(k<0||k>=STEPS.length)return;cur=k;
 document.querySelectorAll('section.step').forEach((s,i)=>s.classList.toggle('on',i===k));
 document.querySelectorAll('#nav button').forEach((b,i)=>b.classList.toggle('on',i===k));
 document.getElementById('bar').style.width=((k+1)/STEPS.length*100)+'%';
 document.getElementById('back').style.visibility=k?'visible':'hidden';
 const nx=document.getElementById('next');nx.style.visibility=k<STEPS.length-1?'visible':'hidden';
 if(k<STEPS.length-1)nx.textContent='Next: '+STEPS[k+1][0]+' →';
 location.hash='s'+(k+1);window.scrollTo(0,0);setTimeout(()=>{drawVisible();if(document.querySelector('section.on #qd'))askInit()},30)}
function showInst(kind,inst,btn){document.querySelectorAll('.inst-'+kind).forEach(e=>e.style.display=e.dataset.inst===inst?'block':'none');
 btn.parentNode.querySelectorAll('.tab').forEach(b=>b.classList.toggle('on',b===btn));setTimeout(drawVisible,20)}
function srcExplain(){const s=document.getElementById('srcsel');document.getElementById('srcexp').textContent=SRCEXP[s.value]}
let A=null;
const INK='#222',MUTED='#6b6b6b',FONT={family:'Georgia, serif',size:12};
const pct=v=>Math.round(v*100)+'%';
function chip(k){return `<span class="chip" style="background:${A.cols[k]}"></span>`}
function unitOf(){return A.freq==='W'?(A.horizon===1?'week':'weeks'):'trading days'}
function hEnd(t,n){n=n||A.horizon;const t1=new Date(t);if(A.freq==='W')t1.setDate(t1.getDate()+7*n);else t1.setDate(t1.getDate()+Math.round(n*1.4));return t1.toISOString().slice(0,10)}
function winTxt(){const n=A.path.window;return A.freq==='W'?n+' weeks':n+' trading days'}
function grade(x){if(x.y2===undefined)return x.ok?'R':'W';const a=x.ok,b=x.a===x.y2;return a&&b?'R':!a&&b?'L':a&&!b?'B':'W'}
function okP(x){return x.y2===undefined?x.ok:x.a===x.y2}
const GL={R:['✓','Right','ok'],L:['◐','Right later','ok'],B:['◑','Right only briefly','bad'],W:['✗','Wrong','bad']};
function money(x,v){const p=near(x.t);if(p===null||(A.unit||'').indexOf('EUR/t')<0)return '';return ' (≈ '+(v>=0?'+':'−')+'€'+Math.abs(p*v/100).toFixed(1)+'/t)'}
function sg(k){return k===0?-1:k===A.opts.length-1?1:0}
const spct=v=>(v>=0?'+':'−')+Math.abs(v).toFixed(1)+'%';
function outText(x){return A.outcome==='return'?`the price ${x.out<0?'fell':'rose'} ${Math.abs(x.out).toFixed(1)}%`:`volatility was ${x.out.toFixed(0)}% a year`}
function outShort(x){return A.outcome==='return'?(x.out<0?'−':'+')+Math.abs(x.out).toFixed(1)+'%':'vol. '+x.out.toFixed(0)+'%'}
function near(t){const P=ASK.prices[A.inst];if(!P._m)P._m=Object.fromEntries(P.t.map((d,k)=>[d,P.y[k]]));let d=new Date(t);
 for(let k=0;k<10;k++){const s=d.toISOString().slice(0,10);if(P._m[s]!==undefined)return P._m[s];d.setDate(d.getDate()-1)}return null}
function action(){const v=A.verdict;return v.startsWith('Yes')?'Use this advice as one input for this decision: with news it beat prices alone, beyond chance.':
 v.startsWith('No')?"Don't act on this advice: prices and the time of year alone did as well.":
 'Treat this advice as a hint only: it did a little better than prices alone, but not clearly beyond chance.'}
function askPick(){const dk=document.getElementById('qd').value,Q=ASK.questions.find(q=>q[0]===dk),qi=document.getElementById('qi'),prev=qi.value;
 qi.innerHTML=Q[2].map(([k,n])=>`<option value="${k}">${esc(n)}</option>`).join('');if(Q[2].some(q=>q[0]===prev))qi.value=prev;askInit()}
function askInit(){const qd=document.getElementById('qd');if(!qd)return;const qi=document.getElementById('qi');if(!qi.options.length)return askPick();
 A=ASK.items[qd.value+'|'+qi.value];if(!A)return;
 document.getElementById('choice').innerHTML='<div class="choice">'+A.opts.map((o,k)=>`<div style="border-top-color:${A.cols[k]}"><b>${esc(o)}</b><span>right if the ${esc(A.bands[k])}</span></div>`).join('')+'</div>';
 const sl=document.getElementById('slider');sl.max=A.rows.length-1;let last=A.rows.length-1;if(A.path)while(last>0&&A.rows[last].y2===undefined)last--;sl.value=last;
 askTimeline();askTrust();askAll();askShow()}
function askMove(d){const sl=document.getElementById('slider');sl.value=Math.max(0,Math.min(+sl.max,+sl.value+d));askShow()}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function fmt(t){return new Date(t).toLocaleDateString('en-GB',{day:'2-digit',month:'short',year:'numeric'})}
const GN={news:'News',px:'Prices',season:'Time of year'};
function optBar(x){return '<div class="vs">'+A.opts.map((o,k)=>`<div title="${esc(o)} ${pct(x.p[k])}" style="width:${(x.p[k]*100).toFixed(1)}%;background:${A.cols[k]};color:${A.cols[k]==='#a3a3a3'?INK:'#fff'};opacity:${k===x.a?1:.5}">${esc(o)} ${pct(x.p[k])}</div>`).join('')+'</div>'}
function hoverOf(r){const g=GL[grade(r)];let s=`${fmt(r.t)}<br><b>Advice: ${esc(A.opts[r.a])}</b> (${pct(r.p[r.a])}${r.cf?', confident':''})<br>`;
 if(r.y2===undefined)return s+`Then ${outText(r)}: `+(r.ok?'✓ right':`✗ wrong, ${esc(A.opts[r.y])} was right`);
 return s+`After ${A.horizon} ${unitOf()}: ${spct(r.out)} · average over ${winTxt()}: ${spct(r.pm)}<br>${g[0]} ${g[1]} · following it vs waiting: ${spct(r.pay)}`}
function askTimeline(){const P=ASK.prices[A.inst],R=A.rows,W=A.freq==='W';const c0=new Date(A.cutoff);c0.setDate(c0.getDate()-(W?120:60));
 const xs=[],ys=[];P.t.forEach((d,k)=>{if(new Date(d)>=c0){xs.push(d);ys.push(P.y[k])}});
 const step=(W?7:1)*864e5,iso=ms=>new Date(ms).toISOString().slice(0,10);
 const shapes=[{type:'rect',xref:'x',yref:'y domain',x0:xs[0],x1:A.cutoff,y0:0,y1:1,fillcolor:'#efefec',line:{width:0},layer:'below'}];
 const ann=[{x:xs[0],y:1,yref:'y domain',xanchor:'left',yanchor:'top',text:'learning',showarrow:false,font:{size:11,color:MUTED}}];
 let s=0,alt=0;for(let i=1;i<=R.length;i++){if(i<R.length&&R[i].a===R[s].a)continue;
  const x0=R[s].t,x1=i<R.length?R[i].t:iso(new Date(R[i-1].t).getTime()+step);
  shapes.push({type:'rect',xref:'x',yref:'y domain',x0,x1,y0:0,y1:1,fillcolor:A.cols[R[s].a],opacity:.15,line:{width:0},layer:'below'});
  if(i-s>=(W?6:25)){ann.push({x:iso((new Date(x0).getTime()+new Date(x1).getTime())/2),y:alt?.9:1,yref:'y domain',yanchor:'top',
   text:esc(A.opts[R[s].a]),showarrow:false,font:{size:11,color:INK},bgcolor:'rgba(255,255,255,.75)'});alt=1-alt}
  s=i}
 A._shapes=shapes;const ms=W?7:5,tr=[{x:xs,y:ys,mode:'lines',line:{color:INK,width:1.5},hoverinfo:'skip',showlegend:false}];
 A.opts.forEach((o,k)=>{const I=R.map((r,i)=>i).filter(i=>R[i].a===k);if(!I.length)return;
  tr.push({x:I.map(i=>R[i].t),y:I.map(i=>near(R[i].t)),mode:'markers',name:o,legendgroup:'o'+k,customdata:I,text:I.map(i=>hoverOf(R[i])),
   hovertemplate:'%{text}<extra></extra>',marker:{size:ms,color:A.cols[k],line:{color:'#fff',width:1}}});
  tr.push({type:'bar',x:I.map(i=>R[i].t),y:I.map(()=>1),base:0,yaxis:'y2',width:step*.9,legendgroup:'o'+k,showlegend:false,customdata:I,
   text:I.map(i=>hoverOf(R[i])),textposition:'none',hovertemplate:'%{text}<extra></extra>',marker:{color:A.cols[k],opacity:I.map(i=>R[i].cf?1:.4)}})});
 (A.path?[['R','Right','circle','#2e6b30'],['L','Right later','circle-open','#2e6b30'],['B','Right only briefly','x-open','#9e2a2b'],['W','Wrong','x','#9e2a2b']]:
  [['R','Right','circle','#2e6b30'],['W','Wrong','x','#9e2a2b']]).forEach(([gk,nm,sy,c])=>{const I=R.map((r,i)=>i).filter(i=>grade(R[i])===gk);if(!I.length)return;
  tr.push({x:I.map(i=>R[i].t),y:I.map(()=>1.55),yaxis:'y2',mode:'markers',name:nm,customdata:I,text:I.map(i=>hoverOf(R[i])),
   hovertemplate:'%{text}<extra></extra>',marker:{symbol:sy,size:W?7:4,color:c,line:{color:c,width:1.5}}})});
 const el=document.getElementById('asktl');
 Plotly.newPlot(el,tr,{height:400,margin:{l:55,r:10,t:30,b:30},font:FONT,hovermode:'closest',bargap:0,
  legend:{orientation:'h',x:0,y:1.1,font:{size:12}},
  xaxis:{anchor:'y2',showgrid:false},yaxis:{domain:[.3,1],gridcolor:'#eee',title:{text:'price',font:{size:11,color:MUTED}}},
  yaxis2:{domain:[0,.2],range:[0,2],fixedrange:true,showgrid:false,zeroline:false,tickvals:[.5,1.55],ticktext:['Advice','Right?']},
  shapes,annotations:ann},CFG);
 if(el.removeAllListeners)el.removeAllListeners('plotly_click');
 el.on('plotly_click',e=>{const p=e.points[0];if(!p||typeof p.customdata!=='number')return;const sl=document.getElementById('slider');sl.value=p.customdata;askShow();
  document.getElementById('ask').scrollIntoView({behavior:'smooth',block:'start'})});
 const cnt=A.opts.map((o,k)=>[k,R.filter(r=>r.a===k).length]).filter(c=>c[1]);
 document.getElementById('tlhead').innerHTML=`<div class="bottom"><div class="h">Bottom line for ${esc(A.question.toLowerCase())} · ${esc(A.iname)}</div><div>${esc(action())}</div>
  <div class="small">Over ${R.length} dates after ${fmt(A.cutoff)} it advised `+cnt.map(([k,n])=>`${chip(k)}${esc(A.opts[k])} ${n}×`).join(' · ')+`; right ${pct(A.hit)} at the deadline`+(A.path?`, ${pct(A.path.hit_path)} judged over the following ${winTxt()}. Following every call would have gained ${spct(A.path.pay)} of the price per call on average versus waiting (prices alone: ${spct(A.path.pay_price)})`:'')+`.</div></div>`}
function askTrust(){const R=A.rows,N=R.length;
 const yy=r=>r.y2===undefined?r.y:r.y2;
 const T=A.opts.map((o,k)=>{const s=R.filter(r=>r.a===k),n=s.length,pv=s.filter(r=>r.pay!==undefined);return{k,o,n,h:n?s.filter(okP).length/n:null,f:R.filter(r=>yy(r)===k).length/N,
  pay:pv.length?pv.reduce((a,r)=>a+r.pay,0)/pv.length:null}});
 const read=t=>t.n<5?'too few to judge':t.h>=t.f+.1?'clearly better than always doing it':t.h>t.f?'slightly better than always doing it':'no better than always doing it';
 const best=T.filter(t=>t.n>=5&&t.h>=t.f+.1).sort((a,b)=>(b.h-b.f)-(a.h-a.f))[0];
 document.getElementById('trust').innerHTML=`<div class="card"><div class="h">Which of its advice to trust</div><table class="ex trust"><tr class="th"><td>When it said</td><td>times</td><td>it was right</td><td>right anyway*</td>${A.path?'<td>gain per call</td>':''}<td>reading</td></tr>`+
  T.map(t=>`<tr><td>${chip(t.k)} ${esc(t.o)}</td><td>${t.n}</td><td>${t.n?`<span class="minibar" style="width:${Math.round(t.h*60)}px"></span> ${pct(t.h)}`:'–'}</td><td>${pct(t.f)}</td>${A.path?`<td>${t.pay===null?'–':sg(t.k)===0?'0 (waits)':spct(t.pay)}</td>`:''}<td>${read(t)}</td></tr>`).join('')+
  `</table><div class="small">${A.path?`Judged over the ${winTxt()} after each call (average price), not only at the deadline. `:''}* how often that option was the right one over the same dates, i.e. what you would score by always doing it.${A.path?' Gain per call: average price move over the window in the direction of the advice, versus waiting.':''} `+
  (best?`<b>Most useful: '${esc(best.o)}'</b>, right ${pct(best.h)} of ${best.n} times against ${pct(best.f)} by default.`:'None of its advice beat simply always doing the same thing by a clear margin (10 points).')+`</div></div>`}
function askShow(){const i=+document.getElementById('slider').value,x=A.rows[i],u=unitOf();
 const conf=x.cf?'<span class="badge">confident</span>':'<span class="badge low">low confidence</span>';
 const gk=grade(x),G=GL[gk],res=`<span class="res ${G[2]}">${G[0]} ${G[1]}</span>`,yb=x.y2===undefined?x.y:x.y2;
 document.getElementById('ask').innerHTML=`<div class="two"><div class="card" style="border-top:4px solid ${A.cols[x.a]}"><div class="h">On ${fmt(x.t)} it advised</div>
  <div class="big">${chip(x.a)}<b>${esc(A.opts[x.a])}</b> ${conf}</div><div class="small">It expected the ${esc(A.bands[x.a])}: ${pct(x.p[x.a])} likely; next best '${esc(A.opts[x.ru])}' at ${pct(x.p[x.ru])}.</div>${optBar(x)}
  <div class="small">Seen: ${x.n} new article(s) on ${esc(A.iname)}, plus earlier news and prices. Date ${i+1} of ${A.rows.length}.</div></div>
  <div class="card" style="border-top:4px solid ${A.cols[x.y]}"><div class="h">What happened next</div><div class="big">${res}</div>
  <div class="small">At the deadline (${A.horizon} ${u}) ${outText(x)}${x.y2===undefined?'':`; over the following ${winTxt()} the average price was ${spct(x.pm)} from the day of the advice`}. So the right call was ${chip(yb)}<b>${esc(A.opts[yb])}</b>${x.y2!==undefined&&x.y2!==x.y?` (at the deadline alone: '${esc(A.opts[x.y])}')`:''}.</div>
  ${A.path&&x.y2===undefined?`<div class="small">The ${winTxt()} after this date have not all passed yet, so it is judged at the deadline only.</div>`:''}<div class="small">${x.pay===undefined?(x.ok?'Following the advice would have paid off.':`Following it meant '${esc(A.opts[x.a])}' when '${esc(A.opts[x.y])}' was needed.`):
   sg(x.a)===0?`Waiting neither gains nor loses; acting '${esc(A.opts[Math.abs(x.pm)<1e-9?x.a:(x.pm<0?0:A.opts.length-1)])}' would have made ${spct(Math.abs(x.pm))}${money(x,Math.abs(x.pm))}.`:
   `Following it versus waiting: <b>${spct(x.pay)}</b> of the price${money(x,x.pay)}.`}</div></div></div>`;
 const heads=x.h.length?x.h.map(h=>`<div class="nw"><span class="dir">${h[1]==='bullish'?'▲ price up':h[1]==='bearish'?'▼ price down':'• neutral'}</span> ${esc(h[0])} <span style="color:#8a8a8a">— ${esc(h[2])}</span></div>`).join(''):'<div style="color:#8a8a8a">No new relevant news this period: the advice rests on prices, season and earlier news.</div>';
 document.getElementById('asknews').innerHTML=`<div class="card"><div class="h">News it read that period</div>${heads}</div>`;
 const g=Object.entries(x.g).filter(e=>e[1]>=.005).sort((a,b)=>b[1]-a[1]).map(([k,v])=>`${GN[k]} ${pct(v)}`).join(' · ');
 document.getElementById('askwhyhead').innerHTML=`<div class="small"><b>${esc(A.opts[x.a])}</b> (${pct(x.p[x.a])}) beat <b>${esc(A.opts[x.ru])}</b> (${pct(x.p[x.ru])}).${g?' Weight by input: '+g+'.':''}</div>`;
 const R=[...x.r].reverse(),wy=document.getElementById('askwhy');
 if(!R.length){Plotly.purge(wy);wy.style.display='none';document.getElementById('askwhynote').innerHTML='<p class="small">No input stood out: the model leaned on what was usual while it learned.</p>'}
 else{wy.style.display='';const mx=Math.max(.1,...R.map(v=>Math.abs(v[2])))*1.45;
  Plotly.react(wy,[{type:'bar',orientation:'h',x:R.map(v=>v[2]),y:R.map(v=>v[0]),marker:{color:R.map(v=>v[2]>0?A.cols[x.a]:A.cols[x.ru])},
   text:R.map(v=>pct(v[3])),textposition:'outside',cliponaxis:false,hovertemplate:'%{y}: %{text} of the weight<extra></extra>'}],
   {height:70+28*R.length,margin:{l:160,r:30,t:28,b:10},font:FONT,showlegend:false,
    xaxis:{range:[-mx,mx],showticklabels:false,zeroline:true,zerolinecolor:'#8a8a8a',showgrid:false,fixedrange:true},yaxis:{fixedrange:true},
    annotations:[{x:-mx,y:1.13,yref:'paper',text:'← for '+esc(A.opts[x.ru]),showarrow:false,xanchor:'left',font:{color:INK,size:11}},
                 {x:mx,y:1.13,yref:'paper',text:'for '+esc(A.opts[x.a])+' →',showarrow:false,xanchor:'right',font:{color:INK,size:11}}]},CFG);
  document.getElementById('askwhynote').innerHTML=`<p class="small">Each bar is one reason; the number is its share of the total weight.${A.exact?'':' Reasons come from a logistic regression trained on the same data as the chosen model.'}</p>`}
 const P=ASK.prices[A.inst],t1=hEnd(x.t),tw=A.path?hEnd(x.t,A.path.window):t1,lo=new Date(x.t);lo.setDate(lo.getDate()-(A.freq==='W'?70:30));const hi=new Date(tw);hi.setDate(hi.getDate()+10);
 const xs=[],ys=[];P.t.forEach((d,k)=>{const dd=new Date(d);if(dd>=lo&&dd<=hi){xs.push(d);ys.push(P.y[k])}});
 const p0=near(x.t),p1=near(t1);
 Plotly.react('askpath',[{x:xs,y:ys,mode:'lines',line:{color:INK,width:1.5},hovertemplate:'%{x|%d %b %Y}: %{y:.2f}<extra></extra>',showlegend:false},
  {x:[x.t,t1],y:[p0,p1],mode:'markers',marker:{size:9,color:[A.cols[x.a],A.cols[x.y]],line:{color:'#fff',width:2}},hoverinfo:'skip',showlegend:false}],
  {height:230,margin:{l:55,r:20,t:34,b:30},font:FONT,yaxis:{gridcolor:'#eee'},xaxis:{showgrid:false},
   shapes:[{type:'rect',xref:'x',yref:'paper',x0:x.t,x1:t1,y0:0,y1:1,fillcolor:A.cols[x.a],opacity:.2,line:{width:0},layer:'below'},
    ...(x.pm!==undefined?[{type:'rect',xref:'x',yref:'paper',x0:t1,x1:tw,y0:0,y1:1,fillcolor:A.cols[x.a],opacity:.07,line:{width:0},layer:'below'},
     {type:'line',xref:'x',yref:'y',x0:x.t,x1:tw,y0:p0*(1+x.pm/100),y1:p0*(1+x.pm/100),line:{color:INK,width:1.2,dash:'dash'}}]:[])],
   annotations:[{x:x.t,y:1.0,yref:'paper',yanchor:'bottom',xanchor:'right',text:'Advice: <b>'+esc(A.opts[x.a])+'</b>',showarrow:false,font:{size:12,color:INK}},
    x.pm===undefined?{x:t1,y:1.0,yref:'paper',yanchor:'bottom',xanchor:'left',text:outShort(x)+' · '+(x.ok?'✓ right':'✗ wrong'),showarrow:false,font:{size:12,color:x.ok?'#2e6b30':'#9e2a2b'}}:
     {x:tw,y:p0*(1+x.pm/100),xanchor:'right',yanchor:'bottom',text:`average over ${winTxt()}: ${spct(x.pm)} · ${GL[grade(x)][0]} ${GL[grade(x)][1].toLowerCase()}`,showarrow:false,font:{size:12,color:INK},bgcolor:'rgba(255,255,255,.8)'},
    {x:t1,y:0,yref:'paper',yanchor:'bottom',xanchor:'right',text:'deadline',showarrow:false,font:{size:11,color:MUTED}}]},CFG);
 const el=document.getElementById('asktl');if(el&&el.data)Plotly.relayout(el,{shapes:[...A._shapes,{type:'line',xref:'x',yref:'paper',x0:x.t,x1:x.t,y0:0,y1:1,line:{color:'#1f4e79',width:1.5,dash:'dot'}}]})}
function askAll(){const g=1/A.opts.length,B=[['With news',A.hit,'#1f4e79']];if(A.path)return askAllPath();
 if(A.hit_conf!==null)B.push([`With news, confident dates only (${A.n_conf})`,A.hit_conf,'#6d93bd']);
 B.push(['Prices & season, no news',A.hit_price,'#b5b5b5'],[`Always '${A.usual}'`,A.hit_major,'#b5b5b5'],['Guessing',g,'#dcdcdc']);const Bv=[...B].reverse();
 Plotly.newPlot('askscore',[{type:'bar',orientation:'h',y:Bv.map(b=>b[0]),x:Bv.map(b=>b[1]),marker:{color:Bv.map(b=>b[2])},text:Bv.map(b=>pct(b[1])),
  textposition:'outside',cliponaxis:false,hovertemplate:'%{y}: %{text} right<extra></extra>'}],
  {height:50+34*B.length,margin:{l:250,r:40,t:6,b:34},font:FONT,showlegend:false,bargap:.4,
   xaxis:{range:[0,1],tickformat:'.0%',gridcolor:'#eee',fixedrange:true,title:{text:'share of right answers',font:{size:11,color:MUTED}}},yaxis:{fixedrange:true}},CFG);
 document.getElementById('score').innerHTML=`<p class="small">Over ${A.rows.length} dates after the cutoff. 'Confident': dates where the chosen option led the next by at least 20 points. 'Always ${esc(A.usual)}' is the most common right option while learning; it can score well on plain hit rate by ignoring the other options, so the verdict uses balanced accuracy, which weighs every option equally.</p>`;
 document.getElementById('verdict').innerHTML=`<div class="bottom"><div class="h">Bottom line: what to do</div><div class="big">${esc(action())}</div><div class="small">${esc(A.verdict)}</div></div>`}

function askAllPath(){const Q=A.path,g=1/A.opts.length,L=['With news','Prices & season, no news',`Always '${A.usual}'`,'Guessing'];
 const d1=[A.hit,A.hit_price,A.hit_major,g],d2=[Q.hit_path,Q.hit_path_price,Q.hit_path_usual,g],pay=[Q.pay,Q.pay_price,Q.pay_usual,0];
 const Lr=[...L].reverse(),rv=a=>[...a].reverse();
 Plotly.newPlot('askscore',[
  {type:'bar',orientation:'h',name:'right at the deadline',y:Lr,x:rv(d1),marker:{color:'#b5b5b5'},text:rv(d1).map(pct),textposition:'outside',cliponaxis:false,hovertemplate:'%{y}: %{text} right at the deadline<extra></extra>'},
  {type:'bar',orientation:'h',name:`right over the following ${winTxt()}`,y:Lr,x:rv(d2),marker:{color:'#1f4e79'},text:rv(d2).map(pct),textposition:'outside',cliponaxis:false,hovertemplate:'%{y}: %{text} right over the window<extra></extra>'}],
  {height:260,margin:{l:200,r:40,t:30,b:34},font:FONT,barmode:'group',bargap:.3,legend:{orientation:'h',x:0,y:1.12},
   xaxis:{range:[0,1],tickformat:'.0%',gridcolor:'#eee',fixedrange:true,title:{text:'share of right answers',font:{size:11,color:MUTED}}},yaxis:{fixedrange:true}},CFG);
 const pl=['With news','Prices & season, no news',`Always '${A.usual}'`,'Always wait'],mx=Math.max(.5,...pay.map(Math.abs))*1.5;
 document.getElementById('score').innerHTML=`<div class="chart" id="askpay"></div><p class="small">Over ${A.rows.length} dates after the cutoff. A call is judged two ways: at its deadline (${A.horizon} ${unitOf()}), and over the following ${winTxt()} using the average price, which is what selling or buying evenly over that time would get; a sale before a small rise and a steep fall counts as right, and a call right only for a few days counts as wrong. Gain per call: the average price move over the window in the direction of the advice ('sell' gains when prices fall, 'buy' or 'store' when they rise, 'wait' is zero). `+
  (isNaN(Q.pay_p)||Q.pay_p===null?'':`With news versus prices alone: ${spct(Q.pay-Q.pay_price)} per call; chance of a gap this large without a real difference p = ${Q.pay_p.toFixed(2)}${Q.pay_p<.05?' (clear)':' (not clear)'}.`)+`</p>`;
 Plotly.newPlot('askpay',[{type:'bar',orientation:'h',y:[...pl].reverse(),x:rv(pay),marker:{color:rv(pay.map((v,i)=>i===0?'#1f4e79':'#b5b5b5'))},text:rv(pay).map(v=>spct(v)),textposition:'outside',cliponaxis:false,
  hovertemplate:'%{y}: %{text} of the price per call<extra></extra>'}],{height:200,margin:{l:200,r:50,t:10,b:34},font:FONT,showlegend:false,bargap:.4,
  xaxis:{range:[-mx,mx],gridcolor:'#eee',zerolinecolor:INK,fixedrange:true,ticksuffix:'%',title:{text:'average gain per call versus waiting (% of the price)',font:{size:11,color:MUTED}}},yaxis:{fixedrange:true}},CFG);
 document.getElementById('verdict').innerHTML=`<div class="bottom"><div class="h">Bottom line: what to do</div><div class="big">${esc(action())}</div><div class="small">${esc(A.verdict)} Judged over the following ${winTxt()}, it was right ${pct(Q.hit_path)} of the time (prices alone ${pct(Q.hit_path_price)}) and gained ${spct(Q.pay)} per call (prices alone ${spct(Q.pay_price)}).</div></div>`}
const nav=document.getElementById('nav');STEPS.forEach((s,i)=>{const b=document.createElement('button');b.textContent=(i+1)+' '+s[0];b.onclick=()=>go(i);nav.appendChild(b)});
document.querySelectorAll('.tabs').forEach(t=>{const b=t.querySelector('.tab');if(b)b.click()});
const h=parseInt((location.hash||'').replace('#s',''));go(isNaN(h)?0:h-1);
const sel=document.getElementById('srcsel');if(sel)srcExplain();
</script></body></html>"""


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else None))
