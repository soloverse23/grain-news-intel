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


def _fig(fig: go.Figure, height: int | None = None) -> dict:
    if height:
        fig.update_layout(height=height)
    fig.update_layout(legend=dict(orientation="h", y=-0.25, x=0), margin=dict(l=50, r=10, t=10, b=40))
    return json.loads(fig.to_json())


def _flow(a, al, verb, b, bl) -> str:
    return (f"<div class='flow'><div class='fbox'><div class='fnum'>{a}</div><div class='flab'>{al}</div></div>"
            f"<div class='fverb'>{verb}</div><div class='fbox out'><div class='fnum'>{b}</div>"
            f"<div class='flab'>{bl}</div></div></div>")


def _option_colors(dec) -> list[str]:
    if dec.outcome != "return":
        return ["#8a8a8a"] * (dec.K - 1) + [RED]
    return [RED, BLUE] if dec.K == 2 else [RED] + ["#8a8a8a"] * (dec.K - 2) + [BLUE]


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
            "verdict": replay.verdict(r), "usual": r["usual_option"],
            "rows": [{"t": f"{x.period:%Y-%m-%d}", "rec": x.recommendation, "conf": round(float(x.confidence), 3),
                      "out": round(float(x.outcome), 2), "ok": bool(x.correct), "n": int(x.n_articles),
                      "h": [[ti, di, pu] for ti, di, pu in x.headlines[:nh]],
                      "p": [round(v, 3) for v in x.probs], "a": int(x.answer), "ru": int(x.runner_up),
                      "y": int(x.y), "cf": bool(x.confident), "r": x.reasons, "g": x.groups} for x in rows.itertuples()]}
    for inst in insts:
        s = px[inst].dropna()
        ask["prices"][inst] = {"t": [f"{v:%Y-%m-%d}" for v in s.index], "y": [round(float(v), 4) for v in s.values]}
    qopts = "".join(f"<option value='{k}'>{html.escape(v['question'])} — {html.escape(name(v['inst']))}</option>"
                    for k, v in ask["items"].items())
    steps.append(("Ask", "Would it have advised you well?",
                  prelim + "<p class='small'>The system learned from the data up to the cutoff only. Pick a question and step "
                  "through the dates that followed: its answer, then what really happened.</p>"
                  f"<select id='q' onchange='askInit()'>{qopts}</select>"
                  "<div class='stepper'><button onclick='askMove(-1)'>◀</button><input id='slider' type='range' min='0' "
                  "max='0' value='0' oninput='askShow()'><button onclick='askMove(1)'>▶</button></div>"
                  "<div id='choice'></div><div id='ask'></div><div class='chart' id='askwhy'></div><div id='askwhynote'></div>"
                  "<div id='asknews'></div><div class='chart' id='askpath'></div><div id='askres'></div>"
                  "<h4>Its record over all later dates</h4><div id='score'></div><div class='chart' id='askall'></div>"
                  "<div id='verdict'></div>"
                  + _why("The model learns once from the data before the cutoff (the last periods are left out because "
                         "their outcome was not known yet). It is then frozen and asked at every later date, seeing "
                         "only news and prices up to that date. 'Prices & season' is the same model without news; "
                         "'usual answer' always gives the most common answer while learning.")))

    # 10 result
    from . import effect
    covd = pns["D"]["MSI_all"].notna() if "MSI_all" in pns["D"] else None
    R = effect.report(sev, p, engine.daily_instruments(p, insts), five, decs["five_day"].K if "five_day" in decs else 3, st_,
                      covered=covd)
    ew, ag = R["early"], R["agility_summary"]
    if len(ew["moves"]):
        by = ew["by_category"].dropna(subset=["mean_lead_days"]).sort_values("mean_lead_days")
        fig = go.Figure(go.Bar(x=by["mean_lead_days"], y=by["category"], orientation="h", marker_color=BLUE,
                               text=[f"{l:.1f} days · {cv:.0%} of moves" + (f" · {ct:.0%} of alarms true" if pd.notna(ct) else "")
                                     for l, cv, ct in zip(by["mean_lead_days"], by["coverage"], by["came_true"])],
                               textposition="outside", cliponaxis=False))
        fig.update_xaxes(range=[0, by["mean_lead_days"].max() * 2.4])
        figs["lead"] = _fig(style(fig, "", 70 + 34 * len(by), xtitle="average trading days before the market showed the move"))
        body = prelim + (_flow(num(len(ew["moves"])), "big price moves", "was there news first?", f"{ew['coverage']:.0%}",
                      f"warned · median {ew['median_lead']:.0f} days earlier")
                + "<h4>1 · How many days earlier does it warn?</h4>"
                + f"<div class='metrics'><div>Early-warning lead<b>{ew['median_lead']:.0f} trading days</b></div>"
                  f"<div>Big moves warned<b>{ew['coverage']:.0%}</b></div>"
                  f"<div>Warned ≥ 3 days ahead<b>{ew['share_lead_ge3']:.0%}</b></div></div>"
                + "<div class='chart' id='lead'></div>"
                + _take(f"By theme: {html.escape(str(by.iloc[-1]['category']))} news warned earliest "
                        f"({by.iloc[-1]['mean_lead_days']:.1f} days on average). Strong stories were followed by a big move "
                        f"their way {ew['came_true']:.0%} of the time (by chance: {ew['chance']:.0%}).")
                + "<h4>2 · How much does the market depend on the news?</h4>"
                + f"<div class='metrics'><div>News pointed the right way<b>{ew['coverage']:.0%}</b></div>"
                  f"<div>…the wrong way<b>{ew['wrong_way_coverage']:.0%}</b></div>"
                  f"<div>News share of decision weight<b>{_pct(R['news_weight_share'])}</b></div></div>"
                + _take(f"Right-way news came before {R['dependence_points']:.0f} points more of the big moves than "
                        "wrong-way news. " + (f"News carries on average {R['news_weight_share']:.0%} of the weight in "
                        "the 5-day decision." if pd.notna(R['news_weight_share']) else
                        "The 5-day decision found no input worth weighting yet (too little data).")))
        if ag:
            C = R["agility_curve"]
            fig = go.Figure()
            fig.add_vrect(x0=-10.5, x1=-0.5, fillcolor="#f2f2f0", line_width=0, layer="below")
            fig.add_trace(go.Scatter(x=C["day"], y=C["news"], name="with news", line=dict(color=BLUE, width=2)))
            fig.add_trace(go.Scatter(x=C["day"], y=C["no_news"], name="without news",
                                     line=dict(color=GREY, width=2, dash="dot")))
            fig.add_hline(y=.75, line_dash="dot", line_color=INK, line_width=1)
            fig.update_yaxes(range=[0, 1], tickformat=".0%")
            figs["agility"] = _fig(style(fig, "", 260, "share giving the right option",
                                         xtitle="trading days from the day the market showed the move"))
            body += ("<h4>3 · How much agility does it add?</h4>"
                     + f"<div class='metrics'><div>Agility gain<b>{ag['agility_gain']:+d} days</b></div>"
                       f"<div>Earlier than without news<b>{ag['earlier']:.0%}</b></div>"
                       f"<div>Right before the market<b>{ag['right_before_news']:.0%}</b></div></div>"
                     + f"<p class='small'>Reliable (≥ 75% right) from day {ag['reliable_day_news']} with news, day "
                       f"{ag['reliable_day_no_news']} without (0 = the day the market showed the move). Without news "
                       f"right before the market {ag['right_before_no_news']:.0%}. Per move: earlier {ag['earlier']:.0%}, "
                       f"same {ag['same']:.0%}, later {ag['later']:.0%}.</p>"
                     + "<div class='chart' id='agility'></div>")
        lines = [f"<b>Early warning:</b> news announced {ew['coverage']:.0%} of big price moves, a median "
                 f"<b>{ew['median_lead']:.0f} trading days</b> before the market showed them (right-way "
                 f"{ew['coverage']:.0%} vs wrong-way {ew['wrong_way_coverage']:.0%})."]
        if ag:
            lines.append(f"<b>Agility:</b> with news, the 5-day decision becomes reliable (≥ 75% right) "
                         f"<b>{ag['agility_gain']:+d} days</b> earlier than the same model without news (day "
                         f"{ag['reliable_day_news']} vs {ag['reliable_day_no_news']} relative to the market showing "
                         f"the move); per move it was earlier in {ag['earlier']:.0%} of cases, later in {ag['later']:.0%}.")
        if "skill_gain" in R:
            lines.append(f"<b>Decisions:</b> balanced accuracy {R['skill_over_chance_news'] * 100:+.1f} points over "
                         f"chance with news vs {R['skill_over_chance_no_news'] * 100:+.1f} without; a clear, non-random "
                         f"gain in {R['clear_gain']} of {R['cases']} question × commodity cases.")
        body += "<h4>Conclusion</h4><ul>" + "".join(f"<li>{x}</li>" for x in lines) + "</ul>"
        body += _why(f"Big move: a change over {effect.MOVE_DAYS} trading days in the largest "
                     f"{100 - effect.MOVE_PCT}% for that commodity; overlapping moves are counted once. The market "
                     "'shows' a move on the first day half of it has happened. A move is warned when a new story on "
                     "the same commodity, pointing the same way, appeared from 5 days before the move began until "
                     "that day; the lead is counted from the earliest such story. Wrong-way news is the same count "
                     "for stories pointing against the move: the level news without information would reach. "
                     "Agility uses the 5-day decision on dates after the cutoff only (model frozen): for how many days "
                     "before the market showed the move it had been giving the right option without interruption, "
                     "with news and with the same model without news. Measurements on past data, not guarantees.")
        steps.append(("Result", "Does it work, and how much earlier?", body))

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
 location.hash='s'+(k+1);window.scrollTo(0,0);setTimeout(()=>{drawVisible();if(document.querySelector('section.on #q'))askInit()},30)}
function showInst(kind,inst,btn){document.querySelectorAll('.inst-'+kind).forEach(e=>e.style.display=e.dataset.inst===inst?'block':'none');
 btn.parentNode.querySelectorAll('.tab').forEach(b=>b.classList.toggle('on',b===btn));setTimeout(drawVisible,20)}
function srcExplain(){const s=document.getElementById('srcsel');document.getElementById('srcexp').textContent=SRCEXP[s.value]}
let A=null;
function askInit(){if(!document.getElementById('q'))return;A=ASK.items[document.getElementById('q').value];if(!A)return;const sl=document.getElementById('slider');
 document.getElementById('choice').innerHTML='<div class="choice">'+A.opts.map((o,k)=>`<div style="border-top-color:${A.cols[k]}"><b>${esc(o)}</b><span>right if the ${esc(A.bands[k])}</span></div>`).join('')+'</div>';
 sl.max=A.rows.length-1;sl.value=0;askAll();askShow()}
function askMove(d){const sl=document.getElementById('slider');sl.value=Math.max(0,Math.min(+sl.max,+sl.value+d));askShow()}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function fmt(t){return new Date(t).toLocaleDateString('en-GB',{day:'2-digit',month:'short',year:'numeric'})}
const GN={news:'News',px:'Prices',season:'Time of year'};
function optBar(x){return '<div class="vs">'+A.opts.map((o,k)=>`<div title="${esc(o)} ${Math.round(x.p[k]*100)}%" style="width:${(x.p[k]*100).toFixed(1)}%;background:${A.cols[k]};opacity:${k===x.a?1:.45}">${esc(o)} ${Math.round(x.p[k]*100)}%</div>`).join('')+'</div>'}
function askWhy(x){const g=x.g;
 const gt=Object.entries(g).filter(e=>e[1]>=.005).sort((a,b)=>b[1]-a[1]).map(([k,v])=>`${GN[k]} <b>${Math.round(v*100)}%</b>`).join(' · ');
 return `<div class="card"><div class="h">Why this answer</div><div><b>${esc(A.opts[x.a])}</b> (${Math.round(x.p[x.a]*100)}%) won over <b>${esc(A.opts[x.ru])}</b> (${Math.round(x.p[x.ru]*100)}%).</div>
 <div class="small">Weight by input: ${gt}</div></div>`}
function askShow(){const i=+document.getElementById('slider').value,x=A.rows[i];const unit=A.freq==='W'?'weeks':'trading days';
 const heads=x.h.length?x.h.map(h=>`<div><span style="color:${h[1]==='bullish'?'#1f4e79':h[1]==='bearish'?'#9e2a2b':'#8a8a8a'}">■</span> ${esc(h[0])} <span style="color:#8a8a8a">— ${esc(h[2])}</span></div>`).join(''):'<div style="color:#8a8a8a">No new relevant news this period.</div>';
 document.getElementById('ask').innerHTML=`<div class="card"><div class="h">Answer on ${fmt(x.t)} · learned up to ${fmt(A.cutoff)}</div><div class="big"><b>${esc(x.rec)}</b>${x.cf?' · confident':''}</div>${optBar(x)}<div class="small">${x.n} new article(s) on ${esc(A.iname)}, plus earlier news and prices</div></div>`+askWhy(x);
 document.getElementById('asknews').innerHTML=`<div class="card"><div class="h">News behind it</div>${heads}</div>`;
 const R=[...x.r].reverse(),mx=Math.max(0.1,...R.map(v=>Math.abs(v[2])))*1.35;
 Plotly.react('askwhy',[{type:'bar',orientation:'h',x:R.map(v=>v[2]),y:R.map(v=>v[0]),marker:{color:R.map(v=>v[2]>0?A.cols[x.a]:A.cols[x.ru])},
  text:R.map(v=>Math.round(v[3]*100)+'%'),textposition:'outside',cliponaxis:false,hovertemplate:'%{y}: %{text} of the weight<extra></extra>'}],
  {height:70+30*R.length,margin:{l:190,r:30,t:28,b:10},font:{family:'Georgia, serif',size:12},showlegend:false,
   xaxis:{range:[-mx,mx],showticklabels:false,zeroline:true,zerolinecolor:'#8a8a8a',showgrid:false},
   annotations:[{x:-mx,y:1.12,yref:'paper',text:'← '+esc(A.opts[x.ru]),showarrow:false,xanchor:'left',font:{color:A.cols[x.ru]}},
                {x:mx,y:1.12,yref:'paper',text:esc(A.opts[x.a])+' →',showarrow:false,xanchor:'right',font:{color:A.cols[x.a]}}]},CFG);
 document.getElementById('askwhynote').innerHTML=`<p class="small">Each bar is one reason: its direction shows which of the two leading options it favours, the number its share of the total weight.${A.exact?'':' Reasons come from a logistic regression trained on the same data as the chosen model.'}</p>`;
 const P=ASK.prices[A.inst],t0=new Date(x.t),t1=new Date(t0);if(A.freq==='W')t1.setDate(t1.getDate()+7*A.horizon);else t1.setDate(t1.getDate()+Math.round(A.horizon*1.4));
 const lo=new Date(t0);lo.setDate(lo.getDate()-60);const hi=new Date(t1);hi.setDate(hi.getDate()+10);
 const xs=[],ys=[];P.t.forEach((d,k)=>{const dd=new Date(d);if(dd>=lo&&dd<=hi){xs.push(d);ys.push(P.y[k])}});
 Plotly.react('askpath',[{x:xs,y:ys,mode:'lines',line:{color:'#222',width:1.3}}],{height:200,margin:{l:45,r:10,t:10,b:30},font:{family:'Georgia, serif',size:12},
  shapes:[{type:'rect',xref:'x',yref:'paper',x0:x.t,x1:t1.toISOString().slice(0,10),y0:0,y1:1,fillcolor:'#f2f2f0',line:{width:0},layer:'below'}],showlegend:false},CFG);
 const then=A.outcome==='return'?`The price ${x.out<0?'fell':'rose'} ${Math.abs(x.out).toFixed(1)}% over the next ${A.horizon} ${unit} (shaded).`:`Volatility over the next ${A.horizon} ${unit}: ${x.out.toFixed(0)}% (annualised).`;
 document.getElementById('askres').innerHTML=`<div class="take">${then} The right choice was <b>${esc(A.opts[x.y])}</b>; the answer was <b class="${x.ok?'ok':'bad'}">${x.ok?'right':'wrong'}</b>.</div>`;
 const el=document.getElementById('askall');if(el&&el.data)Plotly.relayout(el,{shapes:[{type:'line',xref:'x',yref:'paper',x0:x.t,x1:x.t,y0:0,y1:1,line:{color:'#1f4e79',width:1}}]})}
function askAll(){const P=ASK.prices[A.inst];const c0=new Date(A.cutoff);c0.setDate(c0.getDate()-200);
 const xs=[],ys=[];P.t.forEach((d,k)=>{if(new Date(d)>=c0){xs.push(d);ys.push(P.y[k])}});
 const map=Object.fromEntries(P.t.map((d,k)=>[d,P.y[k]]));const near=t=>{let d=new Date(t);for(let k=0;k<7;k++){const s=d.toISOString().slice(0,10);if(map[s]!==undefined)return map[s];d.setDate(d.getDate()-1)}return null};
 document.getElementById('score').innerHTML=`<div class="metrics"><div>With news<b>${Math.round(A.hit*100)}%</b></div><div>When confident<b>${A.hit_conf===null?'–':Math.round(A.hit_conf*100)+'%'}</b></div><div>Prices &amp; season<b>${Math.round(A.hit_price*100)}%</b></div><div>Usual answer<b>${Math.round(A.hit_major*100)}%</b></div></div><p class="small">Share of right answers over ${A.rows.length} dates after the cutoff; 'when confident': the ${A.n_conf} dates where the chosen option led the next by at least 20 points. Guessing: ${Math.round(100/A.opts.length)}%. 'Usual answer' always says '${esc(A.usual)}', the most common right option while learning; it can score well on plain hit rate by ignoring the other options, so the verdict uses balanced accuracy, which weighs every option equally.</p>`;
 Plotly.newPlot('askall',[{x:xs,y:ys,mode:'lines',line:{color:'#222',width:1},hoverinfo:'skip'},
  {x:A.rows.map(r=>r.t),y:A.rows.map(r=>near(r.t)),mode:'markers',marker:{size:6,color:A.rows.map(r=>r.ok?'#2e6b30':'#9e2a2b')},text:A.rows.map(r=>r.rec),hovertemplate:'%{x}: %{text}<extra></extra>'}],
  {height:240,margin:{l:45,r:10,t:10,b:30},showlegend:false,font:{family:'Georgia, serif',size:12},
   shapes:[{type:'rect',xref:'x',yref:'paper',x0:xs[0],x1:A.cutoff,y0:0,y1:1,fillcolor:'#f2f2f0',line:{width:0},layer:'below'}]},CFG);
 document.getElementById('verdict').innerHTML=`<div class="take">${esc(A.verdict)}</div>`}
const nav=document.getElementById('nav');STEPS.forEach((s,i)=>{const b=document.createElement('button');b.textContent=(i+1)+' '+s[0];b.onclick=()=>go(i);nav.appendChild(b)});
document.querySelectorAll('.tabs').forEach(t=>{const b=t.querySelector('.tab');if(b)b.click()});
const h=parseInt((location.hash||'').replace('#s',''));go(isNaN(h)?0:h-1);
const sel=document.getElementById('srcsel');if(sel)srcExplain();
</script></body></html>"""


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else None))
