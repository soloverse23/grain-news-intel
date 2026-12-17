"""Figures in one restrained style (serif, white background, thin axes, few colours)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

INK, GREY, LIGHT = "#222222", "#8a8a8a", "#d9d9d9"
BLUE, RED = "#1f4e79", "#9e2a2b"
SERIES = [BLUE, RED, "#4d4d4d", "#6b8e23", "#b8860b", "#5f4b8b"]
FONT = "Georgia, 'Times New Roman', serif"


def style(fig: go.Figure, title: str = "", height: int = 340, ytitle: str = "", xtitle: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, family=FONT, color=INK), x=0, xanchor="left"),
        font=dict(family=FONT, size=12, color=INK), height=height,
        paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=55, r=15, t=40 if title else 15, b=45),
        legend=dict(orientation="h", y=-0.2, x=0, font=dict(size=11)), hovermode="x unified",
    )
    ax = dict(showline=True, linecolor=INK, linewidth=0.8, ticks="outside", tickcolor=INK,
              ticklen=4, gridcolor="#efefef", zeroline=False)
    fig.update_xaxes(**ax, title_text=xtitle)
    fig.update_yaxes(**ax, title_text=ytitle)
    return fig


def funnel(f: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Bar(x=f["n"], y=f["step"].str.replace("_", " "), orientation="h",
                           marker_color=BLUE, text=f["n"], textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    return style(fig, "", 280, xtitle="articles")


def lines(df: pd.DataFrame, cols: list[str], title="", ytitle="", height=340, names=None) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(cols):
        fig.add_trace(go.Scatter(x=df.index, y=df[c], name=(names or {}).get(c, c), mode="lines",
                                 line=dict(width=1.4, color=SERIES[i % len(SERIES)])))
    return style(fig, title, height, ytitle)


def bars(x, y, title="", ytitle="", color=BLUE, height=320, horizontal=False) -> go.Figure:
    fig = go.Figure(go.Bar(x=y if horizontal else x, y=x if horizontal else y, marker_color=color,
                           orientation="h" if horizontal else "v"))
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    return style(fig, title, height, ytitle)


def lead_lag(ll: pd.DataFrame) -> go.Figure:
    col = [RED if p < 0.05 else GREY for p in ll["p_value"]]
    fig = go.Figure(go.Bar(x=ll["lag_weeks"], y=ll["pearson_r"], marker_color=col,
                           customdata=ll["p_value"], hovertemplate="lag %{x}: r=%{y:.3f}, p=%{customdata:.3f}"))
    fig.add_hline(y=0, line_color=INK, line_width=0.8)
    fig.add_vline(x=0, line_color=LIGHT, line_dash="dot")
    return style(fig, "", 300, "Pearson r", "lag k (weeks): corr(MSI_w, r_w+k)")


def event_path(path: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for d, c in (("bullish", BLUE), ("bearish", RED)):
        p = path[path["direction"] == d]
        if len(p):
            fig.add_trace(go.Scatter(x=p["day"], y=p["mean_CAR"] * 100, name=f"{d} (n={int(p['n_events'].iloc[0])})",
                                     mode="lines+markers", marker=dict(size=4), line=dict(color=c, width=1.5)))
    fig.add_vline(x=0, line_color=INK, line_width=0.8)
    fig.add_hline(y=0, line_color=LIGHT)
    return style(fig, "", 320, "mean CAR (%)", "trading days relative to publication")


def calibration(c: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=LIGHT, dash="dot"), name="perfect"))
    fig.add_trace(go.Scatter(x=c["mean_predicted"], y=c["observed_frequency"], mode="lines+markers",
                             text=c["n"], line=dict(color=BLUE), name="model"))
    return style(fig, "", 280, "observed frequency", "predicted probability")


def criteria(df: pd.DataFrame, crit: list[str], labels: dict) -> go.Figure:
    e = df[df["eligible"]]
    fig = go.Figure()
    for i, c in enumerate(crit):
        fig.add_trace(go.Bar(y=e["source"], x=e[f"n_{c}"] * df.attrs.get("weights", {}).get(c, 1 / len(crit)),
                             name=labels[c], orientation="h", marker_color=SERIES[i % len(SERIES)]))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed")
    return style(fig, "", 40 + 34 * len(e), xtitle="weighted contribution to SIS")
