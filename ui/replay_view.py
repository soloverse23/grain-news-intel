"""Ask the system: a past date, the answer it would have given, what really happened, and its record."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gi import engine, prices, replay
from gi.charts import BLUE, GREY, INK, RED, style
from gi.decisions import load_all
from gi.model import returns
from ui.common import chart, panels, takeaway, version

GREEN = "#2e6b30"


@st.cache_data(show_spinner=False, max_entries=16)
def _run(_v, dataset, dec_key, inst, cutoff, model):
    dec = {d.key: d for d in load_all()}[dec_key]
    d, pns = panels(_v)
    p = prices.load()
    ws = engine.WeightedSignal(d, p)
    return replay.run(dec, inst, pd.Timestamp(cutoff), d, pns[dec.freq], returns(p, dec.freq), p, model,
                      msi_w=ws.msi(dec.freq, inst, cutoff))


@st.cache_data(show_spinner=False, max_entries=4)
def _cutoff(_v: str) -> pd.Timestamp:
    """Default learn-up-to date, following the news period of the current dataset."""
    d, _ = panels(_v)
    return replay.default_cutoff(*replay.news_period(d))


def _card(title: str, body: str):
    st.markdown(f"<div style='border:1px solid #d9d9d9;border-radius:4px;padding:.6rem .8rem;margin:.3rem 0 .8rem 0'>"
                f"<div style='font-size:.72rem;color:#8a8a8a;text-transform:uppercase;letter-spacing:.05em'>"
                f"{title}</div>{body}</div>", unsafe_allow_html=True)


def option_colors(dec) -> list[str]:
    """Lowest outcome band first: falling price red, rising blue, in between grey."""
    if dec.outcome != "return":
        return ["#8a8a8a", RED][:dec.K] if dec.K == 2 else ["#8a8a8a"] * (dec.K - 1) + [RED]
    return [RED, BLUE] if dec.K == 2 else [RED] + ["#8a8a8a"] * (dec.K - 2) + [BLUE]


def choice_card(dec):
    """The question as a choice: every option and when it is the right one."""
    cols = option_colors(dec)
    boxes = "".join(
        f"<div style='flex:1 1 150px;border:1px solid #e3e3e3;border-top:3px solid {c};border-radius:3px;"
        f"padding:.45rem .6rem'><div style='font-weight:600'>{html.escape(o)}</div>"
        f"<div style='font-size:.8rem;color:{GREY}'>right if the {html.escape(b)}</div></div>"
        for o, b, c in zip(dec.options, dec.bands(), cols))
    st.markdown(f"<div style='display:flex;gap:.5rem;flex-wrap:wrap;margin:.2rem 0 .8rem 0'>{boxes}</div>",
                unsafe_allow_html=True)


def option_bar(dec, probs, win: int) -> str:
    cols = option_colors(dec)
    return ("<div style='display:flex;height:28px;border-radius:3px;overflow:hidden;margin:.45rem 0 .25rem 0;"
            "font-size:.8rem;color:#fff;line-height:28px'>"
            + "".join(f"<div title='{html.escape(o)} {p:.0%}' style='width:{p * 100:.1f}%;background:{c};"
                      f"opacity:{1 if k == win else .45};padding:0 .4rem;white-space:nowrap;overflow:hidden'>"
                      f"{html.escape(o)} {p:.0%}</div>"
                      for k, (o, p, c) in enumerate(zip(dec.options, probs, cols)))
            + "</div>")


def _reasons(dec, x, exact: bool):
    """Winner against the runner-up, and the weight of every reason behind the choice."""
    win, other = int(x["answer"]), int(x["runner_up"])
    pw, po = x["probs"][win], x["probs"][other]
    rs = x["reasons"]
    groups = x["groups"]
    gtxt = " · ".join(f"{replay.GROUP_NAMES[g]} <b>{v:.0%}</b>" for g, v in
                      sorted(groups.items(), key=lambda kv: -kv[1]) if v >= 0.005)
    _card("Why this answer",
          f"<div style='font-size:.95rem'><b>{html.escape(dec.options[win])}</b> ({pw:.0%}) won over "
          f"<b>{html.escape(dec.options[other])}</b> ({po:.0%}).</div>"
          f"<div style='color:{GREY};font-size:.85rem;margin-top:.2rem'>Weight by input: {gtxt}</div>")
    names = [n for n, *_ in rs][::-1]
    vals = [c for _, _, c, _ in rs][::-1]
    shares = [sh for *_, sh in rs][::-1]
    cw, co = option_colors(dec)[win], option_colors(dec)[other]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=[cw if v > 0 else co for v in vals],
                           text=[f"{s:.0%}" for s in shares], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{text} of the weight<extra></extra>"))
    m = max([abs(v) for v in vals] + [0.1]) * 1.35
    fig.add_vline(x=0, line_color=GREY, line_width=1)
    fig.update_xaxes(range=[-m, m], showticklabels=False)
    fig.add_annotation(x=-m, y=1.08, yref="paper", text=f"← {dec.options[other]}", showarrow=False,
                       xanchor="left", font=dict(color=co, size=12))
    fig.add_annotation(x=m, y=1.08, yref="paper", text=f"{dec.options[win]} →", showarrow=False,
                       xanchor="right", font=dict(color=cw, size=12))
    chart(style(fig, "", 70 + 30 * len(rs)))
    st.caption("Each bar is one reason: its direction shows which of the two leading options it favours, the "
               "number its share of the total weight." + ("" if exact else
               " Reasons come from a logistic regression trained on the same data as the chosen model."))


def view():
    from gi.config import dataset
    eng = engine.load_engine()
    if not eng or not eng.get("decisions"):
        st.info("The decision models have not been trained on this data yet (step 8).")
        return
    decs = [d for d in load_all() if any(k[0] == d.key for k in eng["decisions"])]

    # ---- 1 the question
    st.markdown("**1 · Your question**")
    dec = st.selectbox("Question", decs, format_func=lambda d: d.question, key="rp_dec")
    choice_card(dec)
    c1, c2 = st.columns(2)
    inst = c1.selectbox("Commodity", eng["instruments"], key="rp_inst")
    px = prices.daily_panel(prices.load())[inst].dropna()
    lo, hi = px.index[0] + pd.Timedelta(days=500), px.index[-1] - pd.Timedelta(days=120)
    if lo >= hi:
        st.info("Price history too short.")
        return
    default = min(max(_cutoff(version()), lo), hi)
    cutoff = c2.date_input("System learned up to", default.date(), min_value=lo.date(), max_value=hi.date(),
                           key="rp_cut")
    item = eng["decisions"].get((dec.key, inst))
    model = item["best_model"] if item else "Logistic regression"
    with st.spinner("Learning from the data up to that date"):
        r = _run(version(), dataset(), dec.key, inst, str(cutoff), model)
    if "error" in r:
        st.warning(r["error"])
        return
    rows = r["rows"]
    n = len(rows)
    key = (dec.key, inst, str(cutoff))
    if st.session_state.get("rp_key") != key:
        st.session_state.rp_key, st.session_state.rp_i = key, 0
    dates = [f"{t:%d %b %Y}" for t in rows["period"]]
    b1, b2, b3 = st.columns([1, 4, 1])
    if b1.button("◀", width="stretch", disabled=st.session_state.rp_i == 0):
        st.session_state.rp_i -= 1
    if b3.button("▶", width="stretch", disabled=st.session_state.rp_i >= n - 1):
        st.session_state.rp_i += 1
    pick = b2.select_slider("Ask on", dates, value=dates[st.session_state.rp_i], label_visibility="collapsed")
    st.session_state.rp_i = dates.index(pick)
    x = rows.iloc[st.session_state.rp_i]
    unit = "weeks" if dec.freq == "W" else "trading days"

    # ---- 2 the answer
    st.markdown(f"**2 · The system's answer on {x['period']:%d %b %Y}**")
    heads = "".join(
        f"<div style='margin:.15rem 0'><span style='color:{BLUE if d == 'bullish' else RED if d == 'bearish' else GREY}'>"
        f"■</span> {html.escape(t)} <span style='color:{GREY}'>— {html.escape(p)}</span></div>"
        for t, d, p in x["headlines"]) or f"<div style='color:{GREY}'>No new relevant news this period.</div>"
    _card("Answer", f"<div style='font-size:1.15rem;margin:.2rem 0'><b>{html.escape(x['recommendation'])}</b>"
                    f"{' · confident' if x['confident'] else ''}</div>"
                    + option_bar(dec, x["probs"], int(x["answer"]))
                    + f"<div style='color:{GREY};font-size:.85rem'>based on {x['n_articles']} new article(s) on "
                      f"{inst} and earlier news and prices</div>")
    _reasons(dec, x, r.get("reasons_exact", True))
    _card("News behind it (■ blue = points up, red = points down)", heads)

    # ---- 3 what happened
    st.markdown("**3 · What really happened**")
    t0 = x["period"]
    end = t0 + (pd.Timedelta(weeks=dec.horizon) if dec.freq == "W" else pd.offsets.BDay(dec.horizon))
    seg = px[(px.index >= t0 - pd.Timedelta(days=60)) & (px.index <= end + pd.Timedelta(days=10))]
    fig = go.Figure()
    fig.add_vrect(x0=t0, x1=end, fillcolor="#f2f2f0", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=seg.index, y=seg, mode="lines", line=dict(color=INK, width=1.3), name=inst))
    fig.add_vline(x=t0, line_color=GREY, line_dash="dot")
    chart(style(fig, "", 220, "price"))
    ok = bool(x["correct"])
    then = (f"The price {'fell' if x['outcome'] < 0 else 'rose'} {abs(x['outcome']):.1f}% over the next "
            f"{dec.horizon} {unit} (shaded).") if dec.outcome == "return" else \
        f"Volatility over the next {dec.horizon} {unit}: {x['outcome']:.0f}% (annualised)."
    st.markdown(f"<div class='take'>{then} The right choice was <b>{html.escape(x['right_option'])}</b>; "
                f"the system's answer was "
                f"<b style='color:{GREEN if ok else RED}'>{'right' if ok else 'wrong'}</b>.</div>",
                unsafe_allow_html=True)

    # ---- 4 reliability
    st.markdown(f"**4 · How reliable is it? All {n} dates after {r['cutoff']:%b %Y}**")
    c = st.columns(4)
    c[0].metric("With news", f"{r['hit']:.0%}", help=f"right {int(rows['correct'].sum())} of {n} times")
    nc = int(rows["confident"].sum())
    c[1].metric("When confident", f"{r['hit_confident']:.0%}" if nc else "–",
                help=f"{nc} of {n} dates where the chosen option led the next one by at least 20 points")
    c[2].metric("Prices & season", f"{r['hit_price_only']:.0%}")
    c[3].metric("Usual answer", f"{r['hit_majority']:.0%}", help=f"Always '{r['usual_option']}'. Guessing among {dec.K} options: {1 / dec.K:.0%}")
    st.caption(f"'Usual answer' always says '{r['usual_option']}', the most common right option while learning: it "
               "can score well on plain hit rate by ignoring the other options. The verdict below uses balanced "
               "accuracy, which gives every option equal weight.")
    p = px[px.index >= r["cutoff"] - pd.Timedelta(days=200)]
    fig = go.Figure()
    fig.add_vrect(x0=p.index[0], x1=r["cutoff"], fillcolor="#f2f2f0", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=p.index, y=p, mode="lines", line=dict(color=INK, width=1), showlegend=False))
    rp = p.reindex(rows["period"], method="ffill")
    fig.add_trace(go.Scatter(x=rows["period"], y=rp.values, mode="markers", showlegend=False,
                             marker=dict(color=[GREEN if v else RED for v in rows["correct"]], size=6),
                             text=rows["recommendation"], hovertemplate="%{x|%d %b %Y}: %{text}<extra></extra>"))
    fig.add_vline(x=t0, line_color=BLUE, line_width=1)
    chart(style(fig, "", 240, "price"))
    st.caption("Grey: what it learned from. Dots: every later date, green right, red wrong. Blue line: the date above.")
    t = r["test"]
    takeaway(replay.verdict(r) + (f" Difference in balanced accuracy {t['diff']:+.2f} "
                                   f"(95% interval {t['ci_low']:+.2f} to {t['ci_high']:+.2f})."
                                   if pd.notna(t.get("p_value")) else ""))
    with st.expander("Why"):
        st.markdown(
            f"The model ({model}) learns once from {r['train_start']:%b %Y} to {r['train_end']:%b %Y}. "
            f"The last {dec.horizon} {unit} before the cutoff are left out, because their outcome was not "
            "known yet on that date. It is then frozen and asked at every later date, seeing only news "
            "published and prices observed up to that date — nothing from the future.\n\n"
            f"The model chooses among all {dec.K} options at once; the shares in the bar are its probabilities "
            f"and add up to 100%. Guessing would be right {1 / dec.K:.0%} of the time. "
            "'When confident' counts only dates where the chosen option led the next one by at least 20 points. "
            "'Prices & season' is the same kind of model using price history and time of year, without news; 'usual answer' always "
            "gives the answer that was most common while learning. Balanced accuracy averages the hit rate on "
            "both answers, so a system that always says the same thing scores 0.5. If the 95% interval "
            "includes 0, the advantage over the no-news baseline may be luck.")
