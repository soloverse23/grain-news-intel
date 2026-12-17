"""Replay: step through the test period as the trained system would have lived it."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gi import engine, prices, replay
from gi.charts import BLUE, GREY, INK, LIGHT, RED, style
from gi.decisions import load_all
from gi.model import returns
from ui.common import chart, how, panels, takeaway, version

GREEN = "#2e6b30"


@st.cache_data(show_spinner=False, max_entries=16)
def _run(_v, dec_key, inst, cutoff, model):
    dec = {d.key: d for d in load_all()}[dec_key]
    d, pns = panels(_v)
    p = prices.load()
    return replay.run(dec, inst, pd.Timestamp(cutoff), d, pns[dec.freq], returns(p, dec.freq), p, model)


def view():
    eng = engine.load_engine()
    if not eng or not eng.get("decisions"):
        st.info("Train the decision models first (Analysis, last step).")
        return
    decs = [d for d in load_all() if any(k[0] == d.key for k in eng["decisions"])]
    c1, c2 = st.columns(2)
    dec = c1.selectbox("Decision", decs, format_func=lambda d: d.name, key="rp_dec")
    inst = c2.selectbox("Commodity", eng["instruments"], key="rp_inst")
    item = eng["decisions"].get((dec.key, inst))
    model = item["best_model"] if item else "Logistic regression"
    px = prices.daily_panel(prices.load())[inst].dropna()
    lo, hi = px.index[0] + pd.Timedelta(days=500), px.index[-1] - pd.Timedelta(days=120)
    if lo >= hi:
        st.info("Price history too short for a replay.")
        return
    default = lo + (hi - lo) * 0.55
    cutoff = st.slider("Trained up to", lo.date(), hi.date(), default.date(), format="MMM YYYY", key="rp_cut")
    with st.spinner("Training on data up to the cutoff"):
        r = _run(version(), dec.key, inst, str(cutoff), model)
    if "error" in r:
        st.warning(r["error"])
        return
    rows = r["rows"]

    # timeline: training vs. test, with right/wrong marks
    p = px[px.index >= r["train_start"]]
    fig = go.Figure()
    fig.add_vrect(x0=r["train_start"], x1=r["cutoff"], fillcolor="#f2f2f0", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=p.index, y=p, mode="lines", line=dict(color=INK, width=1), name="price"))
    rp = p.reindex(rows["period"], method="ffill")
    fig.add_trace(go.Scatter(x=rows["period"], y=rp.values, mode="markers", name="right",
                             marker=dict(color=[GREEN if c else RED for c in rows["correct"]], size=6),
                             showlegend=False,
                             text=rows["recommendation"], hovertemplate="%{x|%d %b %Y}: %{text}"))
    fig.add_annotation(x=r["cutoff"], y=1, yref="paper", text="trained up to here", showarrow=False,
                       xanchor="right", font=dict(size=11, color=GREY))
    chart(style(fig, "", 300, "price"))
    st.caption("Grey: training period. Dots: one decision per "
               f"{'week' if dec.freq == 'W' else 'trading day'} after the cutoff — green right, red wrong.")

    # step through
    n = len(rows)
    if "rp_i" not in st.session_state or st.session_state.get("rp_key") != (dec.key, inst, str(cutoff)):
        st.session_state.rp_i, st.session_state.rp_key = 0, (dec.key, inst, str(cutoff))
    b1, b2, b3 = st.columns([1, 2, 1])
    if b1.button("◀", width="stretch", disabled=st.session_state.rp_i == 0):
        st.session_state.rp_i -= 1
    if b3.button("▶", width="stretch", disabled=st.session_state.rp_i >= n - 1):
        st.session_state.rp_i += 1
    i = st.session_state.rp_i
    b2.markdown(f"<div style='text-align:center;padding-top:.4rem'>{i + 1} / {n}</div>", unsafe_allow_html=True)
    x = rows.iloc[i]
    unit = "weeks" if dec.freq == "W" else "trading days"
    st.markdown(f"**{x['period']:%d %b %Y}** · {x['n_articles']} relevant article(s)")
    for title, direction, pub in x["headlines"]:
        col = BLUE if direction == "bullish" else RED if direction == "bearish" else GREY
        st.markdown(f"<div style='margin:.1rem 0'><span style='color:{col}'>■</span> {html.escape(title)} "
                    f"<span style='color:{GREY}'>— {html.escape(pub)}</span></div>", unsafe_allow_html=True)
    if not x["headlines"]:
        st.caption("No relevant news this period; the decision rests on earlier news and prices.")
    ok = bool(x["correct"])
    then = (f"price {'fell' if x['outcome'] < 0 else 'rose'} {abs(x['outcome']):.1f}% over the next "
            f"{dec.horizon} {unit}") if dec.outcome == "return" else \
        f"volatility over the next {dec.horizon} {unit}: {x['outcome']:.0f}% (annualised)"
    st.markdown(f"<div class='take'>System: <b>{html.escape(x['recommendation'])}</b> "
                f"(confidence {x['confidence']:.0%})<br>Then: {then} → "
                f"<b style='color:{GREEN if ok else RED}'>{'right' if ok else 'wrong'}</b></div>",
                unsafe_allow_html=True)

    # scoreboard
    st.markdown("**Scoreboard after the cutoff**")
    c = st.columns(3)
    c[0].metric("System (with news)", f"{r['hit']:.0%}", help=f"{int(rows['correct'].sum())} of {n} right")
    c[1].metric("Prices only", f"{r['hit_price_only']:.0%}")
    c[2].metric("Always the usual answer", f"{r['hit_majority']:.0%}")
    t = r["test"]
    takeaway(replay.verdict(r) + (f" Gain in balanced accuracy {t['diff']:+.2f}, 95% interval "
                                   f"[{t['ci_low']:+.2f}, {t['ci_high']:+.2f}], p = {t['p_value']:.3f}."
                                   if pd.notna(t.get("p_value")) else ""))
    how(f"The model ({model}) is trained once on {r['train_start']:%b %Y}–{r['train_end']:%b %Y}. The last "
        f"{dec.horizon} {unit} before the cutoff are left out because their outcome was not yet known at the "
        "cutoff. It is then frozen and applied to each later period, using only news published and prices "
        "observed up to that period. 'Prices only' is the same model type fitted on price momentum and "
        "volatility alone; 'usual answer' always gives the answer most common in training. The interval "
        "comes from resampling blocks of consecutive periods; if it includes 0, the gain may be luck.")
