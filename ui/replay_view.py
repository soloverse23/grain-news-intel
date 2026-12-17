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


def _card(title: str, body: str):
    st.markdown(f"<div style='border:1px solid #d9d9d9;border-radius:4px;padding:.6rem .8rem;margin:.3rem 0 .8rem 0'>"
                f"<div style='font-size:.72rem;color:#8a8a8a;text-transform:uppercase;letter-spacing:.05em'>"
                f"{title}</div>{body}</div>", unsafe_allow_html=True)


def _reasons(dec, x, exact: bool):
    """The winning answer against the alternative, and the weight of every reason behind it."""
    yes, no = dec.action_if_true, dec.action_if_false
    p = float(x["p"])
    win = yes if p >= .5 else no
    bar = (f"<div style='display:flex;height:26px;border-radius:3px;overflow:hidden;margin:.4rem 0 .2rem 0;"
           f"font-size:.8rem;color:#fff;line-height:26px'>"
           f"<div style='width:{p * 100:.1f}%;background:{BLUE if p >= .5 else '#9fb3c8'};padding-left:.5rem;white-space:nowrap'>"
           f"{html.escape(yes)} {p:.0%}</div><div style='width:{(1 - p) * 100:.1f}%;background:"
           f"{RED if p < .5 else '#d9b3b3'};text-align:right;padding-right:.5rem;white-space:nowrap'>"
           f"{html.escape(no)} {1 - p:.0%}</div></div>")
    rs = x["reasons"]
    groups = {}
    for name, g, c, sh in rs:
        if g:
            groups[g] = groups.get(g, 0) + sh
    gtxt = " · ".join(f"{replay.GROUP_NAMES[g]} <b>{v:.0%}</b>" for g, v in
                      sorted(groups.items(), key=lambda kv: -kv[1]))
    _card("Why this answer", f"<div style='font-size:1.05rem'>Winner: <b>{html.escape(win)}</b></div>{bar}"
                             f"<div style='color:{GREY};font-size:.85rem'>Weight by input: {gtxt}</div>")
    names = [n for n, *_ in rs][::-1]
    vals = [c for _, _, c, _ in rs][::-1]
    shares = [sh for *_, sh in rs][::-1]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h",
                           marker_color=[BLUE if v > 0 else RED for v in vals],
                           text=[f"{s:.0%}" for s in shares], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{text} of the weight<extra></extra>"))
    m = max([abs(v) for v in vals] + [0.1]) * 1.35
    fig.add_vline(x=0, line_color=GREY, line_width=1)
    fig.update_xaxes(range=[-m, m], showticklabels=False)
    fig.add_annotation(x=-m, y=1.08, yref="paper", text=f"← {no}", showarrow=False, xanchor="left",
                       font=dict(color=RED, size=12))
    fig.add_annotation(x=m, y=1.08, yref="paper", text=f"{yes} →", showarrow=False, xanchor="right",
                       font=dict(color=BLUE, size=12))
    chart(style(fig, "", 70 + 30 * len(rs)))
    st.caption("Each bar is one reason: its direction shows which answer it pushes towards, the number its share "
               "of the total weight in this answer." + ("" if exact else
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
    c1, c2 = st.columns(2)
    inst = c1.selectbox("Commodity", eng["instruments"], key="rp_inst")
    px = prices.daily_panel(prices.load())[inst].dropna()
    lo, hi = px.index[0] + pd.Timedelta(days=500), px.index[-1] - pd.Timedelta(days=120)
    if lo >= hi:
        st.info("Price history too short.")
        return
    pref = pd.Timestamp("2021-12-31")
    default = pref if lo <= pref <= hi else lo + (hi - lo) * 0.5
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
    _card("Answer", f"<div style='font-size:1.15rem;margin:.2rem 0'><b>{html.escape(x['recommendation'])}</b></div>"
                    f"<div style='color:{GREY}'>confidence {x['confidence']:.0%} · based on "
                    f"{x['n_articles']} new article(s) and earlier news and prices</div>")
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
    st.markdown(f"<div class='take'>{then} The answer was "
                f"<b style='color:{GREEN if ok else RED}'>{'right' if ok else 'wrong'}</b>.</div>",
                unsafe_allow_html=True)

    # ---- 4 reliability
    st.markdown(f"**4 · How reliable is it? All {n} dates after {r['cutoff']:%b %Y}**")
    c = st.columns(4)
    c[0].metric("With news", f"{r['hit']:.0%}", help=f"right {int(rows['correct'].sum())} of {n} times")
    nc = int(rows["confident"].sum())
    c[1].metric("When confident", f"{r['hit_confident']:.0%}" if nc else "–",
                help=f"{nc} of {n} dates had a probability of at least 60% for its answer")
    c[2].metric("Prices & season", f"{r['hit_price_only']:.0%}")
    c[3].metric("Usual answer", f"{r['hit_majority']:.0%}")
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
            "'When confident' counts only dates where the model gave its answer at least 60% probability. "
            "'Prices & season' is the same kind of model using price history and time of year, without news; 'usual answer' always "
            "gives the answer that was most common while learning. Balanced accuracy averages the hit rate on "
            "both answers, so a system that always says the same thing scores 0.5. If the 95% interval "
            "includes 0, the advantage over the no-news baseline may be luck.")
