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
3. Stories, followed forward in time. Versions of the same news (same commodity and theme,
   each within STORY_DAYS of the story's previous article, at most STORY_SPAN days in all)
   form one story. Articles are processed in publication order and the story is updated
   only with what was known at that moment:
       S_j = sum_{i<=j} w_i s_i / sum_{i<=j} w_i        (weighted vote of all versions so far)
   Each article enters the signal as the change it causes, S_j - S_{j-1}: a new story adds
   its signal, a repeat that agrees changes nothing, a contradicting version pulls it back.
   So repeated coverage is counted once and no later version leaks into an earlier date.
4. Cross-checking the versions. At every update the story records
       consensus_j = |sum w_i s_i| / sum w_i |s_i|     (1 = all versions agree)
       sources_j   = independent sources so far
   A story is *confirmed* when a second independent source agrees with it (consensus
   >= 0.6) and *disputed* when a new version points the other way. Confirmations (signed)
   and disputes are counted per period as separate inputs, next to new stories.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import INSTRUMENT_FOR_COMMODITY
from .prices import daily_panel

HORIZON = 5        # trading days used to judge an article's direction
PRIOR_N = 20       # strength of the shrinkage prior (pseudo-articles)
STORY_DAYS = 3     # max gap between consecutive versions of a story
STORY_SPAN = 14    # max length of a story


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


def story_events(d: pd.DataFrame, weights: dict | None, prior_weight: float = 1.0) -> pd.DataFrame:
    """One row per article, in publication order, carrying the change it causes in its story
    (weighted_signal) and the cross-check events. weights=None: equal weights (ablation).
    The column layout is the one `indicators.panel` expects."""
    a = d.copy()
    a["w"] = 1.0 if weights is None else a["publication"].map(weights).fillna(prior_weight)
    a["inst"] = a["impact_commodity"].map(INSTRUMENT_FOR_COMMODITY).fillna("WHEAT")
    a = a.sort_values(["date", "id"]).reset_index(drop=True)
    n = len(a)
    delta, confirm, dispute, new, story, cons, nsrc = (np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
                                                       np.empty(n, dtype=object), np.zeros(n), np.zeros(n))
    for (inst, cat), g in a.groupby(["inst", "primary_category"], sort=False):
        st = None
        for i in g.index:
            t, w, x, src = a.at[i, "date"], a.at[i, "w"], a.at[i, "signal"], a.at[i, "publication"]
            if st is None or (t - st["last"]).days > STORY_DAYS or (t - st["first"]).days > STORY_SPAN:
                st = {"first": t, "last": t, "A": 0.0, "B": 0.0, "W": 0.0, "S": 0.0, "src": set(),
                      "confirmed": False, "id": f"{inst}|{cat}|{i}"}
                new[i] = 1
            before = st["S"]
            if before != 0 and x != 0 and np.sign(x) != np.sign(before) and w > 0:
                dispute[i] = 1
            st["A"] += w * x
            st["B"] += w * abs(x)
            st["W"] += w
            st["src"].add(src)
            st["last"] = t
            st["S"] = st["A"] / st["W"] if st["W"] > 0 else 0.0
            c = abs(st["A"]) / st["B"] if st["B"] > 0 else 0.0
            if not st["confirmed"] and len(st["src"]) >= 2 and c >= 0.6 and st["S"] != 0:
                st["confirmed"] = True
                confirm[i] = st["S"]
            delta[i], story[i], cons[i], nsrc[i] = st["S"] - before, st["id"], c, len(st["src"])
    a["weighted_signal"], a["confirm"], a["dispute"], a["new_story"] = delta, confirm, dispute, new
    a["story"], a["consensus"], a["story_sources"] = story, cons, nsrc
    a["source_weight"] = a["w"]
    a["top_source"] = a["w"] >= np.nanpercentile(a["w"], 67) if n else False
    return a


def story_panel(ev: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Per period and instrument: signed confirmations, disputes, new stories."""
    from .indicators import _period
    e = ev.copy()
    e["t"] = _period(e["date"], freq)
    out = []
    for col, name in (("confirm", "STCONF"), ("dispute", "STDISP"), ("new_story", "STNEW")):
        pv = e.pivot_table(index="t", columns="inst", values=col, aggfunc="sum", fill_value=0)
        pv.columns = [f"{name}_{c}" for c in pv.columns]
        out.append(pv)
    return pd.concat(out, axis=1)


def story_frame(d: pd.DataFrame, weights: dict | None, prior_weight: float = 1.0) -> pd.DataFrame:
    """Backward-compatible name: the article-level story events."""
    return story_events(d, weights, prior_weight)
