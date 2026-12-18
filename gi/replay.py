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

from .config import INSTRUMENT_FOR_COMMODITY, signal_of
from .decisions import Decision
from .model import CONF_MARGIN, _label, _make, _onehot, _proba, _tune, core_cols, features, margin, outcome, paired_test


_REASONS = [("news_msi_w", "News from reliable sources"), ("news_story_confirmed", "Stories confirmed by a 2nd source"),
            ("news_story_disputed", "Stories disputed"), ("news_story_new", "New stories"), ("news_surprise", "Unexpected news"),
            ("news_msi_all", "News on all grains"), ("news_risk", "Risk news"), ("news_coverage", "Media attention"),
            ("news_gdelt_vol", "Media attention"), ("news_gdelt_tone", "Global media tone"),
            ("news_msi", "News on this commodity"),
            ("px_ctx_ret_l0", "World-market last move"), ("px_ctx_mom", "World-market trend"),
            ("px_ctx_spread", "Gap to the world market"),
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


def _logit_dir(lr, win: int, other: int) -> np.ndarray:
    """Coefficient vector of the log-odds 'winner vs runner-up' (standardised features)."""
    c, cls = lr[-1].coef_, list(np.asarray(lr[-1].classes_, int))
    if len(c) == 1:                          # binary: coef is the log-odds of class 1 vs class 0
        return c[0] if win == cls[1] else -c[0]
    if win not in cls or other not in cls:
        return np.zeros(c.shape[1])
    return c[cls.index(win)] - c[cls.index(other)]


def explain(lr, F: np.ndarray, feats: list[str], win: np.ndarray, other: np.ndarray, top: int = 7) -> list[list]:
    """Per row: the reasons behind choosing the winning option over the runner-up. Each feature adds
    (coef_win - coef_runner-up) x standardised value to the log-odds between the two; contributions
    are summed per readable reason. Positive: supports the winner. Returns per row a list of
    [reason, group, contribution, share of total weight], largest first; the rest is 'Other'."""
    Z = lr[0].transform(F)
    names = [reason_of(f) for f in feats]
    labels = list(dict.fromkeys(names))
    G = np.zeros((len(feats), len(labels)))
    for j, n in enumerate(names):
        G[j, labels.index(n)] = 1
    out, gout = [], []
    gidx = {g: [k for k, (_, gg) in enumerate(labels) if gg == g] for g in GROUP_NAMES}
    for i in range(len(F)):
        row = (Z[i] * _logit_dir(lr, int(win[i]), int(other[i]))) @ G
        tot0 = np.abs(row).sum() or 1.0
        gout.append({g: round(float(np.abs(row[ix]).sum() / tot0), 3) for g, ix in gidx.items()})
        tot = np.abs(row).sum() or 1.0
        order = np.argsort(-np.abs(row))
        items = [[labels[k][0], labels[k][1], round(float(row[k]), 3), round(float(abs(row[k]) / tot), 3)]
                 for k in order[:top] if abs(row[k]) / tot >= 0.005]
        rest = row[order[top:]]
        if len(rest) and np.abs(rest).sum() > 0:
            items.append(["Other", "", round(float(rest.sum()), 3), round(float(np.abs(rest).sum() / tot), 3)])
        out.append(items)
    return out, gout


def run(dec: Decision, instrument: str, cutoff: pd.Timestamp, d: pd.DataFrame, panel: pd.DataFrame,
        ret: pd.DataFrame, prices: pd.DataFrame, model_name: str = "Logistic regression",
        n_headlines: int = 3, msi_w: pd.Series | None = None) -> dict:
    """msi_w: news signal weighted by source track records known at the cutoff."""
    K = dec.K
    X = features(panel, ret, instrument, msi_w)
    o = outcome(dec, prices, instrument, X.index)
    D = X.join(o.rename("outcome")).dropna()
    feats = [c for c in D.columns if c != "outcome"]
    if model_name == "Logistic regression":   # same compact specification as the Learn step
        D = D[core_cols(feats, dec.outcome, dec.freq) + ["outcome"]]
        feats = [c for c in D.columns if c != "outcome"]
    cut = int(D.index.searchsorted(pd.Timestamp(cutoff), side="right"))
    tr_end = cut - dec.horizon
    if tr_end < 30 or cut >= len(D) - 5:
        return {"error": "Too few periods on one side of the cutoff."}
    O, F = D["outcome"].values, D[feats].values
    y_tr = _label(dec, O[:tr_end], O[:tr_end])
    y_te = _label(dec, O[cut:], O[:tr_end])
    if len(set(y_tr)) < 2:
        return {"error": "Training labels contain one option only."}
    hp = _tune(model_name, F[:tr_end], y_tr, dec.horizon, K)
    m = _make(model_name, hp).fit(F[:tr_end], y_tr)
    pr = _proba(m, F[cut:], K)
    pf = [feats.index(c) for c in core_cols(feats, dec.outcome, dec.freq, news=False)]   # no-news twin
    hp0 = _tune("Logistic regression", F[:tr_end][:, pf], y_tr, dec.horizon, K)
    p0 = _proba(_make("Logistic regression", hp0).fit(F[:tr_end][:, pf], y_tr), F[cut:][:, pf], K)
    major = int(np.bincount(y_tr, minlength=K).argmax())

    order = np.argsort(-pr, axis=1)
    win, other = order[:, 0], order[:, 1]
    # reasons: exact for logistic regression; for boosting, a logistic regression on the same data
    lr = m if model_name == "Logistic regression" else _make(
        "Logistic regression", _tune("Logistic regression", F[:tr_end], y_tr, dec.horizon, K)).fit(F[:tr_end], y_tr)
    reasons, gshares = explain(lr, F[cut:], feats, win, other)

    t = D.index[cut:]
    rows = pd.DataFrame({"period": t, "y": y_te, "outcome": O[cut:], "answer": win, "runner_up": other})
    rows["probs"] = [list(map(float, v)) for v in pr]
    rows["recommendation"] = [dec.options[k] for k in win]
    rows["right_option"] = [dec.options[k] for k in y_te]
    rows["confidence"] = pr.max(1)
    rows["correct"] = rows["answer"] == rows["y"]
    rows["price_answer"] = p0.argmax(1)
    rows["price_only_correct"] = p0.argmax(1) == y_te
    rows["majority_correct"] = y_te == major
    rows["msi"] = X["news_msi_w"].reindex(t).values   # X: the compact D may not carry this column
    rows["reasons"] = reasons
    rows["groups"] = gshares
    rows["confident"] = margin(pr) >= CONF_MARGIN

    # headlines of each period, strongest weighted signal first (only those published by then)
    s = d.copy()
    s["period"] = s["date"].dt.to_period("W-FRI").dt.end_time.dt.normalize() if dec.freq == "W" else \
        s["date"].map(pd.offsets.BDay().rollforward).dt.normalize()
    s = s[s["period"].isin(set(t)) &
          (s["impact_commodity"].map(INSTRUMENT_FOR_COMMODITY).fillna("WHEAT") == signal_of(instrument))]
    s["abs"] = s["weighted_signal"].abs()
    s = s.sort_values("abs", ascending=False)
    heads = s.groupby("period").apply(
        lambda g: [(r.title, r.direction, r.publication) for r in g.head(n_headlines).itertuples()],
        include_groups=False)
    counts = s.groupby("period").size()
    rows["headlines"] = rows["period"].map(heads).apply(lambda v: v if isinstance(v, list) else [])
    rows["n_articles"] = rows["period"].map(counts).fillna(0).astype(int)

    P = pd.DataFrame({"y": y_te})
    for name, mat in (("model", pr), ("price_only", p0), ("majority", _onehot(np.full(len(t), major), K))):
        for k in range(K):
            P[f"{name}#{k}"] = mat[:, k]
    block = 4 if dec.freq == "W" else 10
    best_base = "price_only" if rows["price_only_correct"].mean() >= rows["majority_correct"].mean() else "majority"
    test = paired_test(P, "model", best_base, block=block)
    rows["usual"] = dec.options[major]
    pe = path_eval(dec, prices, instrument, rows)
    path = {}
    if pe is not None:
        rows = rows.join(pe.drop(columns=[c for c in pe.columns if c in rows]))
        ok = rows["y_path"] >= 0
        rows["correct_path"] = (rows["answer"] == rows["y_path"]) & ok
        r = rows[ok]
        path = {"window": eval_window(dec), "n_path": int(ok.sum()),
                "hit_path": float((r["answer"] == r["y_path"]).mean()),
                "hit_path_price": float((r["price_answer"] == r["y_path"]).mean()),
                "hit_path_usual": float((r["y_path"] == major).mean()),
                "pay": float(r["pay"].mean()), "pay_price": float(r["pay_price"].mean()),
                "pay_usual": float(r["pay_usual"].mean()),
                "pay_p": _pay_test(r["pay"].values - r["pay_price"].values, block)}
    return {"rows": rows, "n": len(rows), "train_start": D.index[0], "train_end": D.index[tr_end - 1],
            "cutoff": D.index[cut - 1], "test_end": D.index[-1], "hyperparameters": hp,
            "hit": rows["correct"].mean(), "confident_share": rows["confident"].mean(),
            "hit_confident": rows.loc[rows["confident"], "correct"].mean() if rows["confident"].any() else np.nan,
            "hit_price_only": rows["price_only_correct"].mean(),
            "hit_majority": rows["majority_correct"].mean(), "best_baseline": best_base, "chance": 1 / K,
            "usual_option": dec.options[major],
            "test": test, "reasons_exact": model_name == "Logistic regression", "series": D.index, **path}


def _pay_test(diff: np.ndarray, block: int, n: int = 2000, seed: int = 0) -> float:
    """One-sided moving-block bootstrap p-value that the mean payoff difference is <= 0."""
    diff = diff[~np.isnan(diff)]
    if len(diff) < 2 * block:
        return float("nan")
    rng, m = np.random.default_rng(seed), len(diff)
    nb = int(np.ceil(m / block))
    starts = rng.integers(0, m - block + 1, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :m]
    boot = diff[idx].mean(1)
    return float(((boot - boot.mean() + diff.mean()) <= 0).mean())


PREFERRED_CUTOFF = "2021-12-31"


def default_cutoff(start, end, pref: str = PREFERRED_CUTOFF, share: float = 0.6) -> pd.Timestamp:
    """Learn-up-to date for replays: the preferred date if it leaves at least 35% of the news
    period on each side, otherwise the date `share` of the way through it (month end)."""
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    p = pd.Timestamp(pref)
    if a + (b - a) * 0.35 <= p <= b - (b - a) * 0.35:
        return p
    return ((a + (b - a) * share) + pd.offsets.MonthEnd(0)).normalize()


def news_period(d: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    t = pd.to_datetime(d["date"])
    return t.min(), t.max()


def verdict(r: dict) -> str:
    t = r["test"]
    if not np.isfinite(t.get("p_value", np.nan)):
        return "Not enough test periods to judge."
    if t["p_value"] < 0.05 and t["ci_low"] > 0:
        return "Yes: the news-based model did better than the best no-news baseline, beyond chance."
    if t["diff"] > 0:
        return "Unclear: the news-based model did somewhat better, but the gap is within chance variation."
    return "No: over this test period the news-based model did not beat the no-news baseline."


# ---- path-aware evaluation -------------------------------------------------------------------
# The decision label looks at one date (the end of the horizon). A trader judges a call by the
# whole price path after it: a "sell" followed by a small rise and then a steep fall was a good
# sale. The window below extends to twice the horizon (at least four weeks / twenty trading
# days); the outcome is the average price over that window, i.e. what selling or buying evenly
# over it would have got. The rule is symmetric: a call right at the deadline can turn out wrong.

def eval_window(dec: Decision) -> int:
    return max(4 if dec.freq == "W" else 20, 2 * dec.horizon)


def action_signs(dec: Decision) -> np.ndarray:
    """Exposure of each option to the price: -1 gains when it falls (sell, hedge, ship now),
    +1 gains when it rises (buy, store, defer), 0 waits."""
    s = np.zeros(dec.K)
    s[0], s[-1] = -1, 1
    return s


def path_eval(dec: Decision, prices: pd.DataFrame, instrument: str, rows: pd.DataFrame) -> pd.DataFrame | None:
    """Per replay row: average price change over the evaluation window (%), the option whose band
    it falls in, and the payoff (% of the price) of the model's, the no-news twin's and the usual
    answer versus waiting. None for volatility decisions (already measured over a window)."""
    if dec.outcome != "return":
        return None
    from .prices import daily_panel
    px = daily_panel(prices)[instrument].dropna()
    px = px.resample("W-FRI").last().dropna() if dec.freq == "W" else px.asfreq("B").ffill().dropna()
    W, sg = eval_window(dec), action_signs(dec)
    v = px.values
    pos = px.index.searchsorted(pd.DatetimeIndex(rows["period"]), side="right") - 1
    avg = np.array([(v[i + 1:i + W + 1].mean() / v[i] - 1) * 100 if 0 <= i and i + W < len(v) else np.nan for i in pos])
    y2 = np.where(np.isnan(avg), -1, np.digitize(np.nan_to_num(avg), dec.cuts))
    major = dec.options.index(rows["usual"].iloc[0]) if "usual" in rows else None
    out = pd.DataFrame({"path_move": avg, "y_path": y2,
                        "pay": sg[rows["answer"].values] * avg,
                        "pay_price": sg[rows["price_answer"].values] * avg}, index=rows.index)
    if major is not None:
        out["pay_usual"] = sg[major] * avg
    return out
