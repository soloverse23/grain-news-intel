"""Replay: what the system, trained up to a cutoff date, would have recommended afterwards.

The model is fitted once on periods whose outcome was fully known at the cutoff (the last
`horizon` periods before the cutoff are purged, because their outcome lies after it),
then frozen and applied to every later period, in order. Each period's input uses only
news published and prices observed up to that period's end. The answer is compared
with what the price then did, and with two no-news baselines fitted on the same data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import INSTRUMENT_FOR_COMMODITY
from .decisions import Decision
from .model import CONF_BAND, _label, _make, _tune, features, group_cols, outcome, paired_test


_REASONS = [("news_msi_w", "News from reliable sources"), ("news_surprise", "Unexpected news"),
            ("news_msi_all", "News on all grains"), ("news_risk", "Risk news"), ("news_coverage", "Media attention"),
            ("news_gdelt_vol", "Media attention"), ("news_gdelt_tone", "Global media tone"),
            ("news_msi", "News on this commodity"),
            ("px_ret_l0", "Last price move"), ("px_mom", "Price trend"), ("px_vol", "Price volatility"),
            ("px_dev_year", "Price vs one-year average"), ("season_", "Time of year")]
GROUP_NAMES = {"news": "News", "px": "Prices", "season": "Time of year"}


def reason_of(feature: str) -> tuple[str, str]:
    """Readable reason and input group of a model feature."""
    group = "news" if feature.startswith("news_") else "px" if feature.startswith("px_") else "season"
    if feature.startswith("news_cat_"):
        return "Theme: " + feature[9:].replace("_", " "), group
    for pre, name in _REASONS:
        if feature.startswith(pre):
            return name, group
    return feature, group


def explain(lr, F: np.ndarray, feats: list[str], top: int = 7) -> list[list]:
    """Per row: the reasons behind the answer. Each feature contributes coef * standardised value
    to the log-odds of 'yes'; contributions are summed per reason. Returns, per row, a list of
    [reason, group, contribution, share of total weight], largest first; the rest is 'Other'."""
    z = lr[0].transform(F) * lr[-1].coef_[0]
    names = [reason_of(f) for f in feats]
    labels = list(dict.fromkeys(names))
    M = np.zeros((len(F), len(labels)))
    for j, n in enumerate(names):
        M[:, labels.index(n)] += z[:, j]
    out = []
    for row in M:
        tot = np.abs(row).sum() or 1.0
        order = np.argsort(-np.abs(row))
        items = [[labels[k][0], labels[k][1], round(float(row[k]), 3), round(float(abs(row[k]) / tot), 3)]
                 for k in order[:top] if abs(row[k]) / tot >= 0.005]
        rest = row[order[top:]]
        if len(rest) and np.abs(rest).sum() > 0:
            items.append(["Other", "", round(float(rest.sum()), 3), round(float(np.abs(rest).sum() / tot), 3)])
        out.append(items)
    return out


def run(dec: Decision, instrument: str, cutoff: pd.Timestamp, d: pd.DataFrame, panel: pd.DataFrame,
        ret: pd.DataFrame, prices: pd.DataFrame, model_name: str = "Logistic regression",
        n_headlines: int = 3, msi_w: pd.Series | None = None) -> dict:
    """msi_w: news signal weighted by source track records known at the cutoff."""
    X = features(panel, ret, instrument, msi_w)
    o = outcome(dec, prices, instrument, X.index)
    D = X.join(o.rename("outcome")).dropna()
    feats = [c for c in D.columns if c != "outcome"]
    cut = int(D.index.searchsorted(pd.Timestamp(cutoff), side="right"))
    tr_end = cut - dec.horizon
    if tr_end < 30 or cut >= len(D) - 5:
        return {"error": "Too few periods on one side of the cutoff."}
    O, F = D["outcome"].values, D[feats].values
    y_tr = _label(dec, O[:tr_end], O[:tr_end]).astype(int)
    y_te = _label(dec, O[cut:], O[:tr_end]).astype(int)
    if len(set(y_tr)) < 2:
        return {"error": "Training labels contain one class only."}
    hp = _tune(model_name, F[:tr_end], y_tr, dec.horizon)
    m = _make(model_name, hp).fit(F[:tr_end], y_tr)
    p = m.predict_proba(F[cut:])[:, 1]
    # reasons: exact for logistic regression; for boosting, a logistic regression on the same data
    lr = m if model_name == "Logistic regression" else _make(
        "Logistic regression", _tune("Logistic regression", F[:tr_end], y_tr, dec.horizon)).fit(F[:tr_end], y_tr)
    reasons = explain(lr, F[cut:], feats)
    pf = [feats.index(c) for c in group_cols(feats, "price", "season")]
    hp0 = _tune("Logistic regression", F[:tr_end][:, pf], y_tr, dec.horizon)
    p0 = _make("Logistic regression", hp0).fit(F[:tr_end][:, pf], y_tr).predict_proba(F[cut:][:, pf])[:, 1]
    major = float(y_tr.mean() >= 0.5)

    t = D.index[cut:]
    rows = pd.DataFrame({"period": t, "p": p, "y": y_te, "outcome": O[cut:],
                         "price_only": p0, "majority": major})
    rows["answer"] = (rows["p"] >= 0.5).astype(int)
    rows["recommendation"] = np.where(rows["answer"] == 1, dec.action_if_true, dec.action_if_false)
    rows["confidence"] = np.where(rows["answer"] == 1, rows["p"], 1 - rows["p"])
    rows["correct"] = rows["answer"] == rows["y"]
    rows["price_only_correct"] = (rows["price_only"] >= 0.5).astype(int) == rows["y"]
    rows["majority_correct"] = int(major) == rows["y"]
    rows["msi"] = D["news_msi_w"].values[cut:]
    rows["reasons"] = reasons
    rows["confident"] = np.abs(rows["p"] - 0.5) >= CONF_BAND

    # headlines of each period, strongest weighted signal first (only those published by then)
    s = d.copy()
    s["period"] = s["date"].dt.to_period("W-FRI").dt.end_time.dt.normalize() if dec.freq == "W" else \
        s["date"].map(pd.offsets.BDay().rollforward).dt.normalize()
    s = s[s["period"].isin(set(t)) &
          (s["impact_commodity"].map(INSTRUMENT_FOR_COMMODITY).fillna("WHEAT") == instrument)]
    s["abs"] = s["weighted_signal"].abs()
    s = s.sort_values("abs", ascending=False)
    heads = s.groupby("period").apply(
        lambda g: [(r.title, r.direction, r.publication) for r in g.head(n_headlines).itertuples()],
        include_groups=False)
    counts = s.groupby("period").size()
    rows["headlines"] = rows["period"].map(heads).apply(lambda v: v if isinstance(v, list) else [])
    rows["n_articles"] = rows["period"].map(counts).fillna(0).astype(int)

    P = pd.DataFrame({"y": rows["y"].values, "model": rows["p"].values,
                      "price_only": rows["price_only"].values, "majority": rows["majority"].values})
    block = 4 if dec.freq == "W" else 10
    best_base = "price_only" if rows["price_only_correct"].mean() >= rows["majority_correct"].mean() else "majority"
    test = paired_test(P, "model", best_base, block=block)
    return {"rows": rows, "n": len(rows), "train_start": D.index[0], "train_end": D.index[tr_end - 1],
            "cutoff": D.index[cut - 1], "test_end": D.index[-1], "hyperparameters": hp,
            "hit": rows["correct"].mean(), "confident_share": rows["confident"].mean(),
            "hit_confident": rows.loc[rows["confident"], "correct"].mean() if rows["confident"].any() else np.nan,
            "hit_price_only": rows["price_only_correct"].mean(),
            "hit_majority": rows["majority_correct"].mean(), "best_baseline": best_base,
            "test": test, "reasons_exact": model_name == "Logistic regression", "base_rate": float(y_te.mean()), "series": D.index}


def verdict(r: dict) -> str:
    t = r["test"]
    if not np.isfinite(t.get("p_value", np.nan)):
        return "Not enough test periods to judge."
    if t["p_value"] < 0.05 and t["ci_low"] > 0:
        return "Yes: the news-based model did better than the best no-news baseline, beyond chance."
    if t["diff"] > 0:
        return "Unclear: the news-based model did somewhat better, but the gap is within chance variation."
    return "No: over this test period the news-based model did not beat the no-news baseline."
