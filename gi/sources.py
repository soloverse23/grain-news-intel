"""Stage 5: Source evaluation and the Source Intelligence Score (SIS).

Core criteria (as in the research design):
  R  relevance             share of a source's articles that are relevant
  P  specificity           mean informational specificity of its relevant articles
  U  non-redundancy        share of its relevant articles that are the first/original
                           version of their story (canonical in the duplicate cluster)
Extended criteria (reported separately, optional in the composite):
  T  timeliness            in multi-source stories, share in which the source was first
  M  market alignment      hit rate of its directional signals vs. 5-day price change

Small-sample correction: every proportion/mean is shrunk towards the corpus value
(empirical Bayes), x_s = (n_s * xbar_s + a * x_global) / (n_s + a), so sources with very
few articles cannot obtain extreme scores by chance.
Each criterion is min-max normalised across eligible sources; SIS = sum_k w_k * x_k.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

CORE = ["R", "P", "U"]
EXT = ["T", "M"]
LABELS = {"R": "Relevance", "P": "Specificity", "U": "Non-redundancy",
          "T": "Timeliness", "M": "Market alignment"}


def _shrink(num, den, prior, a):
    return (num + a * prior) / (den + a)


def article_frame(clean, dedup, rel_ids, extraction, fwd_returns=None) -> pd.DataFrame:
    """One row per (preprocessed) article with cluster, relevance and extraction fields.
    Duplicates inherit the relevance and extraction of their cluster's canonical article."""
    a = clean[["id", "publication", "date", "agency"]].merge(
        dedup[["id", "cluster", "is_canonical", "cluster_sources"]], on="id")
    canon = a[a["is_canonical"]][["cluster", "id"]].rename(columns={"id": "canon_id"})
    a = a.merge(canon, on="cluster")
    a["relevant"] = a["canon_id"].isin(rel_ids)
    ex = extraction[["id", "specificity", "signal", "impact_commodity"]].rename(columns={"id": "canon_id"})
    a = a.merge(ex, on="canon_id", how="left")
    a["first_in_cluster"] = a["date"] == a.groupby("cluster")["date"].transform("min")
    if fwd_returns is not None:
        a = a.merge(fwd_returns, on=["date", "impact_commodity"], how="left")
    return a


def compute_sis(a: pd.DataFrame, weights: dict | None = None, min_relevant: int = 5,
                prior_strength: float = 10, use_extended: bool = False) -> pd.DataFrame:
    g_rel = a["relevant"].mean()
    r = a[a["relevant"]]
    g_spec = r["specificity"].mean()
    g_canon = r["is_canonical"].mean()
    multi = r[r["cluster_sources"] > 1]
    g_first = multi["first_in_cluster"].mean() if len(multi) else 0.5

    rows = []
    for s, x in a.groupby("publication"):
        xr = x[x["relevant"]]
        xm = xr[xr["cluster_sources"] > 1]
        row = {"source": s, "articles": len(x), "relevant_articles": len(xr),
               "agencies_detected": ", ".join(sorted(set(x["agency"]) - {""})),
               "raw_R": len(xr) / len(x),
               "raw_P": xr["specificity"].mean() if len(xr) else np.nan,
               "raw_U": xr["is_canonical"].mean() if len(xr) else np.nan,
               "raw_T": xm["first_in_cluster"].mean() if len(xm) else np.nan,
               "multi_source_stories": len(xm)}
        row["R"] = _shrink(len(xr), len(x), g_rel, prior_strength)
        row["P"] = _shrink(xr["specificity"].sum(), len(xr), g_spec, prior_strength / 2)
        row["U"] = _shrink(xr["is_canonical"].sum(), len(xr), g_canon, prior_strength / 2)
        row["T"] = _shrink(xm["first_in_cluster"].sum(), len(xm), g_first, prior_strength / 2)
        if "fwd_ret" in xr.columns:
            sig = xr[(xr["signal"] != 0) & xr["fwd_ret"].notna()]
            hits = (np.sign(sig["signal"]) == np.sign(sig["fwd_ret"])).sum()
            row["raw_M"] = hits / len(sig) if len(sig) else np.nan
            row["signals_tested"] = len(sig)
            row["M"] = _shrink(hits, len(sig), 0.5, prior_strength)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["eligible"] = df["relevant_articles"] >= min_relevant
    crit = CORE + ([c for c in EXT if c in df.columns] if use_extended else [])
    el = df["eligible"]
    for c in crit:
        lo, hi = df.loc[el, c].min(), df.loc[el, c].max()
        df[f"n_{c}"] = (df[c] - lo) / (hi - lo) if hi > lo else 0.5
    w = weights or {c: 1 / len(crit) for c in crit}
    tot = sum(w.get(c, 0) for c in crit) or 1
    df["SIS"] = sum(df[f"n_{c}"] * w.get(c, 0) / tot for c in crit)
    df.loc[~el, "SIS"] = np.nan
    df["rank"] = df["SIS"].rank(ascending=False, method="min")
    df.attrs["criteria"], df.attrs["weights"] = crit, {c: w.get(c, 0) / tot for c in crit}
    return df.sort_values(["eligible", "SIS"], ascending=[False, False]).reset_index(drop=True)


def sensitivity(df: pd.DataFrame, draws: int = 2000, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Rank robustness under random weights w ~ Dirichlet(1,...,1)."""
    crit = df.attrs["criteria"]
    e = df[df["eligible"]].reset_index(drop=True)
    if len(e) < 3:
        return pd.DataFrame(), {}
    Z = e[[f"n_{c}" for c in crit]].values
    base = e["SIS"].rank(ascending=False).values
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(len(crit)), size=draws)
    ranks = np.argsort(np.argsort(-(Z @ W.T), axis=0), axis=0) + 1  # sources x draws
    taus = [kendalltau(base, ranks[:, k]).statistic for k in range(draws)]
    loo = {}
    for c in crit:
        keep = [i for i, k in enumerate(crit) if k != c]
        r = (-(Z[:, keep].mean(1))).argsort().argsort() + 1
        loo[f"without_{c}"] = kendalltau(base, r).statistic
    out = pd.DataFrame({
        "source": e["source"], "baseline_rank": base.astype(int),
        "mean_rank": ranks.mean(1).round(2),
        "rank_p05": np.percentile(ranks, 5, axis=1).astype(int),
        "rank_p95": np.percentile(ranks, 95, axis=1).astype(int),
        "p_top3": (ranks <= 3).mean(1).round(3),
    }).sort_values("baseline_rank")
    stats = {"draws": draws, "mean_kendall_tau": float(np.mean(taus)),
             "p05_kendall_tau": float(np.percentile(taus, 5)), **{k: float(v) for k, v in loo.items()}}
    return out, stats


def explain(row: pd.Series, df: pd.DataFrame) -> str:
    crit = df.attrs["criteria"]
    el = df[df["eligible"]]
    if not row["eligible"]:
        return (f"Not ranked: {int(row['relevant_articles'])} relevant articles "
                f"(minimum required for a stable estimate is not met).")
    parts = []
    for c in crit:
        rk = int((el[c] > row[c]).sum() + 1)
        raw = row.get(f"raw_{c}")
        raw_s = f"{raw:.0%}" if c in ("R", "U", "T", "M") and pd.notna(raw) else (f"{raw:.2f}" if pd.notna(raw) else "n/a")
        parts.append(f"{LABELS[c]} {raw_s} (adjusted {row[c]:.2f}, rank {rk}/{len(el)})")
    strongest = max(crit, key=lambda c: row[f"n_{c}"])
    weakest = min(crit, key=lambda c: row[f"n_{c}"])
    return (f"SIS {row['SIS']:.2f}, rank {int(row['rank'])}/{len(el)}. " + "; ".join(parts) +
            f". Strongest criterion: {LABELS[strongest]}; weakest: {LABELS[weakest]}. "
            f"Volume (reported separately): {int(row['articles'])} articles, "
            f"{int(row['relevant_articles'])} relevant.")
