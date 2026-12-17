"""From coded articles to a market signal that learns which sources to trust.

1. Source track record (time-aware). For every coded article with a direction, the
   commodity's price change over the next H trading days after publication is the test:
   a hit if both point the same way. Only articles whose H-day window closed before the
   cutoff are used. Hit rates are shrunk towards 50% (beta prior), so a source with few
   articles cannot look reliable by luck.
2. Source weight = log-odds of the shrunk hit rate, floored at 0:
       w_s = max(0, ln(h_s / (1 - h_s)))
   This is the optimal vote weight for independent noisy voters: a coin-flip source
   (h = 0.5) gets 0, a source right 80% of the time gets 1.39. Sources without history
   before the cutoff get the prior weight (h = prior hit rate of all sources pooled).
3. Story aggregation. Articles on the same commodity and theme within STORY_DAYS of
   the story's first article are one story: it is dated at its first publication (when
   the information became public), and its signal is the weighted vote
       s = sum_i w_i d_i I_i / sum_i w_i ,
   so repeated coverage is counted once, and unreliable or late sources barely move it.
   The number of articles stays available as coverage (salience).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import INSTRUMENT_FOR_COMMODITY
from .prices import daily_panel

HORIZON = 5        # trading days used to judge an article's direction
PRIOR_N = 20       # strength of the shrinkage prior (pseudo-articles)
STORY_DAYS = 3


def article_outcomes(d: pd.DataFrame, prices: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Per directional article: forward log return of its instrument over `horizon` trading
    days after publication, and the date that return was fully known."""
    px = np.log(daily_panel(prices))
    a = d[d["signal"] != 0][["id", "date", "publication", "impact_commodity", "signal"]].copy()
    a["instrument"] = a["impact_commodity"].map(INSTRUMENT_FOR_COMMODITY).fillna("WHEAT")
    out = []
    for inst, g in a.groupby("instrument"):
        if inst not in px:
            continue
        s = px[inst].dropna()
        idx = s.index
        pos = idx.searchsorted(g["date"].values, side="left")  # first close on/after publication
        ok = pos + horizon < len(idx)
        g = g[ok].copy()
        p0 = pos[ok]
        g["fwd"] = s.values[p0 + horizon] - s.values[np.maximum(p0 - 1, 0)]
        g["known_at"] = idx[p0 + horizon]
        out.append(g)
    if not out:
        return pd.DataFrame(columns=list(a.columns) + ["fwd", "known_at", "hit"])
    o = pd.concat(out)
    o["hit"] = np.sign(o["signal"]) == np.sign(o["fwd"])
    return o


def track_record(outcomes: pd.DataFrame, cutoff=None) -> pd.DataFrame:
    """Shrunk hit rate and vote weight per source, from outcomes known before `cutoff`."""
    o = outcomes if cutoff is None else outcomes[outcomes["known_at"] < pd.Timestamp(cutoff)]
    pooled = o["hit"].mean() if len(o) else 0.5
    pooled = float(np.clip(pooled if np.isfinite(pooled) else 0.5, 0.5, 0.95))
    g = o.groupby("publication")["hit"].agg(["sum", "size"]).rename(columns={"sum": "hits", "size": "n"})
    g["hit_rate"] = g["hits"] / g["n"]
    g["shrunk"] = (g["hits"] + PRIOR_N * pooled) / (g["n"] + PRIOR_N)
    a, b = g["hits"] + 1, g["n"] - g["hits"] + 1  # Beta posterior (uniform prior) for the interval
    from scipy.stats import beta
    g["ci_low"], g["ci_high"] = beta.ppf(0.025, a, b), beta.ppf(0.975, a, b)
    g["weight"] = np.maximum(0.0, np.log(g["shrunk"] / (1 - g["shrunk"])))
    g.attrs["pooled"], g.attrs["prior_weight"] = pooled, max(0.0, float(np.log(pooled / (1 - pooled))))
    return g.reset_index().sort_values("weight", ascending=False)


def weights_at(outcomes: pd.DataFrame, cutoff=None) -> tuple[dict, float]:
    tr = track_record(outcomes, cutoff)
    return dict(zip(tr["publication"], tr["weight"])), tr.attrs["prior_weight"]


def stories(d: pd.DataFrame) -> pd.Series:
    """Story id per article: same instrument and primary category, within STORY_DAYS of the
    story's first article."""
    s = d[["date", "impact_commodity", "primary_category"]].copy()
    s["inst"] = s["impact_commodity"].map(INSTRUMENT_FOR_COMMODITY).fillna("WHEAT")
    s = s.sort_values("date")
    sid = pd.Series(index=s.index, dtype=object)
    for (inst, cat), g in s.groupby(["inst", "primary_category"]):
        start, k = None, 0
        for i, t in zip(g.index, g["date"]):
            if start is None or (t - start).days > STORY_DAYS:
                start, k = t, k + 1
            sid[i] = f"{inst}|{cat}|{k}"
    return sid.reindex(d.index)


def story_frame(d: pd.DataFrame, weights: dict | None, prior_weight: float = 1.0) -> pd.DataFrame:
    """Collapse articles into stories (one row each) in the column layout `indicators.panel` expects.
    weights=None: equal weights (ablation)."""
    a = d.copy()
    a["w"] = 1.0 if weights is None else a["publication"].map(weights).fillna(prior_weight)
    a["story"] = stories(a)
    a["wd"] = a["w"] * a["signal"]
    a = a.sort_values("date")
    g = a.groupby("story")
    first = g.head(1).set_index("story")
    wsum = g["w"].sum()
    s = pd.DataFrame({
        "id": first["id"], "date": first["date"], "publication": first["publication"], "title": first["title"],
        "impact_commodity": first["impact_commodity"], "primary_category": first["primary_category"],
        "categories": g["categories"].agg(lambda x: ";".join(sorted(set(";".join(x).split(";"))))),
        "signal": g["signal"].mean(),
        "weighted_signal": (g["wd"].sum() / wsum.where(wsum > 0)).fillna(0.0),
        "intensity": g["intensity"].max(), "risk_flag": g["risk_flag"].max(),
        "cluster_size": g["cluster_size"].sum() if "cluster_size" in a else g.size(),
        "n_articles": g.size(), "n_sources": g["publication"].nunique(),
        "source_weight": g["w"].mean(), "topic": first["topic"] if "topic" in first else -1,
        "top_source": g["w"].max() >= np.nanpercentile(a["w"], 67),
    })
    s["direction"] = np.where(s["weighted_signal"] > 0, "bullish", np.where(s["weighted_signal"] < 0, "bearish", "neutral"))
    return s.reset_index(drop=True)
