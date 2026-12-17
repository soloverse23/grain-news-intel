"""Stage 6: Quantification of textual information.

GNI(c,t) = N(c,t) / N(t)             Grain News Indicator (category share), unique relevant articles
MSI(k,t) = sum_i d_i * I_i * w_s(i)  Market Signal Index for instrument k in period t
           d = +1 bullish / -1 bearish / 0 neutral, I = intensity 0-3, w_s = source weight
RI(t)    = sum_i I_i * 1[risk_i]     Risk Index (direction-free)
Additional panel variables used by the models:
  CAT_c      signed signal of category c (sum of d*I*w over articles in c)
  MSI_top_k  MSI from the top third of sources by SIS
  coverage   number of articles including duplicates (salience of the period's stories)
  TOPIC_j    share of articles in topic j (eight most frequent topics)
Periods: weeks ending Friday ("W") or business days ("D"; weekend news -> next business day).
"""
from __future__ import annotations

import pandas as pd

from .config import CATEGORIES, INSTRUMENT_FOR_COMMODITY

FREQ = {"Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}


def base_frame(clean: pd.DataFrame, extraction: pd.DataFrame, source_weights: dict | None = None,
               dedup: pd.DataFrame | None = None, topics: pd.DataFrame | None = None) -> pd.DataFrame:
    d = extraction.merge(clean[["id", "date", "publication", "title"]], on="id")
    d["date"] = pd.to_datetime(d["date"])
    w = source_weights or {}
    d["source_weight"] = d["publication"].map(w).fillna(1.0) if w else 1.0
    d["weighted_signal"] = d["signal"] * d["source_weight"]
    if w:
        top = pd.Series(w).quantile(2 / 3)
        d["top_source"] = d["publication"].map(w).fillna(0) >= top
    else:
        d["top_source"] = False
    d["cluster_size"] = d["id"].map(dedup.set_index("id")["cluster_size"]) if dedup is not None and len(dedup) else 1
    d["cluster_size"] = pd.to_numeric(d["cluster_size"]).fillna(1)
    d["topic"] = d["id"].map(topics.set_index("id")["topic"]) if topics is not None and len(topics) else -1
    d["topic"] = pd.to_numeric(d["topic"]).fillna(-1).astype(int)
    return d


def gni(d: pd.DataFrame, freq: str = "Q") -> pd.DataFrame:
    p = d["date"].dt.to_period(freq)
    n_t = d.groupby(p).size()
    out = {}
    for c in CATEGORIES:
        has = d["categories"].str.split(";").map(lambda xs: c in xs)
        out[c] = d[has].groupby(p[has]).size().reindex(n_t.index, fill_value=0) / n_t
    df = pd.DataFrame(out)
    df["N_t"] = n_t
    df.index = df.index.astype(str)
    df.index.name = "period"
    return df


def _period(dates: pd.Series, freq: str) -> pd.Series:
    if freq == "W":
        return dates.dt.to_period("W-FRI").dt.end_time.dt.normalize()
    return dates.map(pd.offsets.BDay().rollforward).dt.normalize()


def panel(d: pd.DataFrame, freq: str = "W", weighted: bool = True) -> pd.DataFrame:
    s = d.copy()
    s["t"] = _period(s["date"], freq)
    s["instrument"] = s["impact_commodity"].map(INSTRUMENT_FOR_COMMODITY).fillna("WHEAT")
    sig = "weighted_signal" if weighted else "signal"
    msi = s.pivot_table(index="t", columns="instrument", values=sig, aggfunc="sum", fill_value=0)
    msi.columns = [f"MSI_{c}" for c in msi.columns]
    top = s[s["top_source"]].pivot_table(index="t", columns="instrument", values=sig, aggfunc="sum", fill_value=0)
    top.columns = [f"MSI_top_{c}" for c in top.columns]
    s["risk_int"] = s["intensity"] * s["risk_flag"].astype(int)
    agg = s.groupby("t").agg(articles=("id", "size"), coverage=("cluster_size", "sum"),
                             RI=("risk_int", "sum"), MSI_all=(sig, "sum"))
    parts = [agg, msi, top]
    cats, sgn = {}, {}
    for c in CATEGORIES:
        has = s["categories"].str.split(";").map(lambda xs: c in xs)
        cats[f"GNI_{c}"] = s[has].groupby("t").size()
        sgn[f"CAT_{c}"] = s[has].groupby("t")[sig].sum()
    parts += [pd.DataFrame(cats), pd.DataFrame(sgn)]
    if (s["topic"] >= 0).any():
        top_topics = s["topic"].value_counts().index[:8]
        tp = pd.crosstab(s["t"], s["topic"])[[t for t in top_topics if t in set(s["topic"])]]
        tp.columns = [f"TOPIC_{int(c)}" for c in tp.columns]
        parts.append(tp)
    out = pd.concat(parts, axis=1).fillna(0)
    for c in CATEGORIES:
        out[f"GNI_{c}"] = out[f"GNI_{c}"] / out["articles"].where(out["articles"] > 0, 1)
    for c in [c for c in out.columns if c.startswith("TOPIC_")]:
        out[c] = out[c] / out["articles"].where(out["articles"] > 0, 1)
    full = pd.date_range(out.index.min(), out.index.max(), freq="W-FRI" if freq == "W" else "B")
    return out.reindex(full, fill_value=0).rename_axis("t")


def weekly(d: pd.DataFrame, weighted: bool = True) -> pd.DataFrame:
    return panel(d, "W", weighted)
