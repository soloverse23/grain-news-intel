"""Knowledge engine, part 2: one predictive model per (decision, instrument).

Features (known at the end of period t)
  news:   MSI of the instrument (lags 0-2, sum over 4 periods), surprise z-score of MSI relative
          to its trailing 26-period mean/sd, MSI from top-tier sources, MSI of all news, Risk
          Index, coverage (articles incl. duplicates), signed category signals, GNI shares,
          topic shares
  prices: last return, momentum (4 periods), volatility (4 periods)
Label     defined by the decision (decisions.py), daily or weekly.
Protocol  nested, purged walk-forward. Outer: expanding window, initial 104 weeks / 500 days,
          refit every 13 weeks / 60 days; the last h periods before each test block are purged.
          Inner: hyperparameters chosen on the outer training block only, by time-series
          cross-validation (3 folds, gap h) minimising log-loss. All metrics are out-of-sample.
Methods   news-based: logistic regression (L1/L2), gradient boosting, news rule (sign of MSI);
          no-news baselines: majority class, momentum, price-only model (ablation, same protocol).
Tests     paired moving-block bootstrap of the difference in balanced accuracy between the
          selected news model and the best no-news baseline; Benjamini-Hochberg across all
          decision x instrument pairs.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import model_dir
from .decisions import Decision
from .prices import daily_panel

MODELS = ["Logistic regression", "Gradient boosting"]
NEWS_RULE = "News rule (sign of signal)"
NEWS_ONLY = "News only (ablation)"
PRICE_SEASON = "Prices & season (no news)"
BASELINES = ["Majority baseline", "Momentum baseline", PRICE_SEASON]
CONF_BAND = 0.10   # a call is "confident" when |p - 0.5| >= CONF_BAND (fixed in advance)
GRIDS = {
    "Logistic regression": [{"l1_ratio": r, "alpha": a} for r in (0.0, 1.0) for a in (0.1, 1.0, 10.0)],
    "Gradient boosting": [{"max_depth": d, "learning_rate": 0.05} for d in (2, 3)],
}
SCHEDULE = {"W": {"initial": 104, "min_initial": 52, "step": 13},
            "D": {"initial": 500, "min_initial": 250, "step": 60}}
GROUPS = {"news": "news_", "price": "px_", "season": "season_"}


def group_cols(cols, *groups) -> list[str]:
    return [c for c in cols if any(c.startswith(GROUPS[g]) for g in groups)]


def _make(name, hp=None):
    hp = hp or {}
    if name == "Gradient boosting":
        return HistGradientBoostingClassifier(max_depth=hp.get("max_depth", 2),
                                              learning_rate=hp.get("learning_rate", 0.05),
                                              max_iter=100, l2_regularization=1.0, random_state=0,
                                              class_weight="balanced")
    return make_pipeline(StandardScaler(), LogisticRegression(
        alpha=hp.get("alpha", 1.0), l1_ratio=hp.get("l1_ratio", 0.0), max_iter=3000, class_weight="balanced"))


def returns(prices: pd.DataFrame, freq: str) -> pd.DataFrame:
    px = daily_panel(prices)
    px = px.resample("W-FRI").last() if freq == "W" else px.asfreq("B").ffill()
    return np.log(px).diff()


def features(panel: pd.DataFrame, ret: pd.DataFrame, instrument: str, msi_w: pd.Series | None = None) -> pd.DataFrame:
    """Three groups, all known at the end of period t:
    news_   the news signal of the instrument and its recent history, its surprise relative to
            the trailing 26 periods, risk, coverage, theme signals, media volume and tone;
    px_     price history: last change, short and long momentum, volatility, distance of the
            price from its one-year average (mean reversion);
    season_ time of year (two harmonics of the week / day of the year)."""
    daily = len(panel) > 1 and (panel.index[1] - panel.index[0]).days < 7
    X = pd.DataFrame(index=panel.index)
    own = panel.get(f"MSI_{instrument}", pd.Series(0.0, index=panel.index))
    if daily:
        for k in range(10):
            X[f"news_msi_l{k}"] = own.shift(k)
        X["news_msi_sum10"] = own.rolling(10, min_periods=1).sum()
    else:
        X["news_msi"], X["news_msi_l1"], X["news_msi_l2"] = own, own.shift(1), own.shift(2)
        X["news_msi_sum4"] = own.rolling(4, min_periods=1).sum()
    mu, sd = own.rolling(26, min_periods=8).mean(), own.rolling(26, min_periods=8).std()
    X["news_surprise"] = ((own - mu.shift(1)) / sd.shift(1).replace(0, np.nan)).fillna(0).clip(-5, 5)
    X["news_msi_w"] = own if msi_w is None else msi_w.reindex(panel.index).fillna(0)
    X["news_msi_all"] = panel["MSI_all"]
    X["news_risk"] = panel["RI"]
    X["news_coverage"] = np.log1p(panel["coverage"])
    for c in panel.columns:
        if c.startswith(("CAT_", "GDELT_")):
            X["news_" + c.lower()] = panel[c]
    r = ret[instrument].reindex(X.index) if instrument in ret else pd.Series(np.nan, index=X.index)
    lvl = r.fillna(0).cumsum()
    short, long_, year = (5, 20, 250) if daily else (4, 12, 52)
    X["px_ret_l0"] = r
    X["px_mom_short"] = r.rolling(short).sum()
    X["px_mom_long"] = r.rolling(long_).sum()
    X["px_vol"] = r.rolling(long_).std()
    X["px_dev_year"] = lvl - lvl.rolling(year, min_periods=year // 2).mean()
    doy = X.index.dayofyear.values / 365.25
    for k in (1, 2):
        X[f"season_sin{k}"], X[f"season_cos{k}"] = np.sin(2 * np.pi * k * doy), np.cos(2 * np.pi * k * doy)
    return X


def outcome(dec: Decision, prices: pd.DataFrame, instrument: str, index: pd.DatetimeIndex) -> pd.Series:
    px = daily_panel(prices)[instrument].dropna()
    h = dec.horizon
    lvl = np.log(px.resample("W-FRI").last()) if dec.freq == "W" else np.log(px.asfreq("B").ffill())
    if dec.outcome == "return":
        o = (lvl.shift(-h) - lvl) * 100
    else:
        dr = np.log(px).diff()
        if dec.freq == "W":
            g = dr.resample("W-FRI")
            v, n = g.apply(lambda x: (x ** 2).sum()), g.count()
        else:
            dr = dr.asfreq("B")
            v, n = dr ** 2, dr.notna().astype(int)
        fv = sum(v.shift(-k) for k in range(1, h + 1))
        fn = sum(n.shift(-k) for k in range(1, h + 1))
        o = np.sqrt(fv / fn * 252) * 100
    return o.reindex(index)


def _label(dec: Decision, o: np.ndarray, train_o: np.ndarray) -> np.ndarray:
    thr = dec.threshold if dec.outcome == "return" else np.nanpercentile(train_o, dec.threshold)
    return (o < thr) if dec.op == "<" else (o > thr)


def _tune(name: str, X: np.ndarray, y: np.ndarray, gap: int) -> dict:
    grid = GRIDS.get(name if name in GRIDS else "Logistic regression")
    if len(grid) == 1 or len(y) < 60:
        return grid[0]
    best, best_loss = grid[0], np.inf
    for hp in grid:
        losses = []
        for tr, va in TimeSeriesSplit(n_splits=3, gap=gap).split(X):
            if len(set(y[tr])) < 2:
                continue
            p = _make(name, hp).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
            losses.append(log_loss(y[va], np.clip(p, 1e-4, 1 - 1e-4), labels=[0, 1]))
        if losses and np.mean(losses) < best_loss:
            best, best_loss = hp, float(np.mean(losses))
    return best


def walk_forward(dec: Decision, X: pd.DataFrame, o: pd.Series, tune: bool = True, msi_w_at=None):
    """Nested, purged, expanding-window walk-forward. `msi_w_at(cutoff)` returns the news signal
    weighted with source weights learned only from outcomes known before `cutoff`."""
    D = X.join(o.rename("outcome")).dropna(subset=["outcome"])
    D = D.dropna()
    feats = [c for c in D.columns if c != "outcome"]
    sets = {"Logistic regression": feats, "Gradient boosting": feats,
            NEWS_ONLY: group_cols(feats, "news"),
            "Prices & season (no news)": group_cols(feats, "price", "season")}
    O = D["outcome"].values
    h, sch = dec.horizon, SCHEDULE[dec.freq]
    initial = sch["initial"] if len(D) > sch["initial"] + 2 * sch["step"] else sch["min_initial"]
    blocks, chosen, hps = [], [], {}
    wi = feats.index("news_msi_w")
    for bno, start in enumerate(range(initial, len(D), sch["step"])):
        tr_end = start - h
        if tr_end < sch["min_initial"] // 2:
            continue
        te = slice(start, min(start + sch["step"], len(D)))
        Fall = D[feats].values.copy()
        if msi_w_at is not None:   # source weights from outcomes known before the test block
            Fall[:, wi] = msi_w_at(D.index[start]).reindex(D.index).fillna(0).values
        y_tr = _label(dec, O[:tr_end], O[:tr_end]).astype(int)
        y_te = _label(dec, O[te], O[:tr_end]).astype(int)
        b = {"t": D.index[te], "y": y_te, "outcome": O[te]}
        for name, cols in sets.items():
            idx = [feats.index(c) for c in cols]
            Ftr, Fte = Fall[:tr_end][:, idx], Fall[te][:, idx]
            if len(set(y_tr)) < 2 or not idx:
                b[name] = np.full(len(y_te), y_tr.mean())
                continue
            kind = "Gradient boosting" if name == "Gradient boosting" else "Logistic regression"
            if tune and (bno % 2 == 0 or name not in hps):   # re-tune every second block
                hps[name] = _tune(kind, Ftr, y_tr, h)
            hp = hps.get(name, {})
            chosen.append({"model": name, "block_start": str(D.index[start].date()), **hp})
            b[name] = _make(kind, hp).fit(Ftr, y_tr).predict_proba(Fte)[:, 1]
        major = float(y_tr.mean() >= 0.5)
        b["Majority baseline"] = np.full(len(y_te), major)
        up = D["px_ret_l0"].values[te] > 0
        msi = D["news_msi_sum10" if dec.freq == "D" else "news_msi"].values[te]
        news_up = np.where(msi > 0, 1.0, np.where(msi < 0, 0.0, np.nan))
        if dec.outcome == "return":
            mom, news = (up, news_up) if dec.op == ">" else (~up, 1 - news_up)
        else:
            mom = D["px_vol"].values[te] > np.nanpercentile(D["px_vol"].values[:tr_end], dec.threshold)
            news = (D["news_risk"].values[te] > np.nanpercentile(D["news_risk"].values[:tr_end],
                                                                 dec.threshold)).astype(float)
        b["Momentum baseline"] = np.asarray(mom, dtype=float)
        b[NEWS_RULE] = np.where(np.isnan(news), major, news)
        blocks.append(pd.DataFrame(b))
    if not blocks:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    P = pd.concat(blocks).set_index("t")
    return P, evaluate(P), pd.DataFrame(chosen)


ALL_METHODS = MODELS + [NEWS_ONLY, NEWS_RULE] + BASELINES


def evaluate(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y = P["y"].values
    for name in [m for m in ALL_METHODS if m in P]:
        p = P[name].values
        hard = (p >= 0.5).astype(int)
        act, no = P["outcome"].values[hard == 1], P["outcome"].values[hard == 0]
        conf = np.abs(p - 0.5) >= CONF_BAND
        rows.append({
            "model": name, "uses_news": name not in BASELINES, "n": len(P), "base_rate": y.mean(),
            "accuracy": accuracy_score(y, hard), "balanced_accuracy": balanced_accuracy_score(y, hard),
            "precision": precision_score(y, hard, zero_division=0), "recall": recall_score(y, hard, zero_division=0),
            "f1": f1_score(y, hard, zero_division=0),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 and len(set(np.round(p, 6))) > 2 else np.nan,
            "brier": brier_score_loss(y, np.clip(p, 0, 1)),
            "confident_share": float(conf.mean()),
            "confident_accuracy": float((hard[conf] == y[conf]).mean()) if conf.any() else np.nan,
            "periods_action": int(hard.sum()),
            "mean_outcome_action": float(np.mean(act)) if len(act) else np.nan,
            "mean_outcome_no_action": float(np.mean(no)) if len(no) else np.nan,
        })
    return pd.DataFrame(rows)


def _blocks(T, block, rng):
    starts = np.arange(T - block + 1)
    return np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, T // block + 1)])[:T]


def paired_test(P: pd.DataFrame, model: str, baseline: str, n: int = 1000, block: int = 4, seed: int = 0) -> dict:
    """H0: balanced accuracy(model) <= balanced accuracy(baseline). Moving-block bootstrap of the
    paired difference; one-sided p-value from the centred bootstrap distribution."""
    rng = np.random.default_rng(seed)
    y, a, b = P["y"].values, (P[model].values >= 0.5).astype(int), (P[baseline].values >= 0.5).astype(int)
    T = len(y)
    if T < 3 * block or len(set(y)) < 2:
        return {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan}
    obs = balanced_accuracy_score(y, a) - balanced_accuracy_score(y, b)
    diffs = []
    for _ in range(n):
        idx = _blocks(T, block, rng)
        if len(set(y[idx])) < 2:
            continue
        diffs.append(balanced_accuracy_score(y[idx], a[idx]) - balanced_accuracy_score(y[idx], b[idx]))
    diffs = np.array(diffs)
    p = float(np.mean(diffs - diffs.mean() >= obs))
    return {"diff": float(obs), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "p_value": p}


def benjamini_hochberg(p: pd.Series) -> pd.Series:
    v = p.astype(float)
    q = pd.Series(np.nan, index=p.index)
    s = v[v.notna()].sort_values()
    if len(s):
        m = len(s)
        adj = (s * m / np.arange(1, m + 1)).iloc[::-1].cummin().iloc[::-1].clip(upper=1)
        q[adj.index] = adj
    return q


def block_bootstrap_ci(P: pd.DataFrame, model: str, n: int = 500, block: int = 4, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y, p = P["y"].values, P[model].values
    T = len(y)
    if T < 2 * block:
        return {}
    accs, aucs = [], []
    for _ in range(n):
        idx = _blocks(T, block, rng)
        yy, pp = y[idx], p[idx]
        if len(set(yy)) < 2:
            continue
        accs.append(balanced_accuracy_score(yy, (pp >= 0.5).astype(int)))
        if len(set(np.round(pp, 6))) > 2:
            aucs.append(roc_auc_score(yy, pp))
    out = {"bal_acc_ci": (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5)))}
    if aucs:
        out["auc_ci"] = (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)))
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def confidence(P: pd.DataFrame, model: str, p_now: float, width: float = 0.1) -> dict:
    p = P[model].values
    side = p_now >= 0.5
    m = (np.abs(p - p_now) <= width) & ((p >= 0.5) == side)
    n = int(m.sum())
    k = int(((P["y"].values[m] == 1) == side).sum())
    lo, hi = wilson(k, n)
    return {"similar_past_predictions": n, "hit_rate": k / n if n else np.nan, "ci_low": lo, "ci_high": hi}


def calibration_table(P: pd.DataFrame, model: str, bins: int = 5) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(P[model].values, edges) - 1, 0, bins - 1)
    return pd.DataFrame([{"prob_bin": f"{edges[i]:.1f}-{edges[i + 1]:.1f}", "n": int((b == i).sum()),
                          "mean_predicted": float(P[model].values[b == i].mean()),
                          "observed_frequency": float(P["y"].values[b == i].mean())}
                         for i in range(bins) if (b == i).any()])


def fit_final(dec: Decision, X: pd.DataFrame, o: pd.Series, instrument: str, name: str) -> dict:
    D = X.join(o.rename("outcome")).dropna()
    feats = [c for c in D.columns if c != "outcome"]
    O = D["outcome"].values
    y = _label(dec, O, O).astype(int)
    hp = _tune(name, D[feats].values, y, dec.horizon)
    m = _make(name, hp).fit(D[feats].values, y)
    thr = dec.threshold if dec.outcome == "return" else float(np.nanpercentile(O, dec.threshold))
    imp = None
    if name == "Logistic regression":
        imp = pd.DataFrame({"feature": feats, "std_coefficient": m[-1].coef_[0]}).sort_values(
            "std_coefficient", key=np.abs, ascending=False)
    meta = {"decision": dec.key, "instrument": instrument, "model": name, "hyperparameters": hp,
            "features": feats, "label_threshold_value": thr, "train_start": str(D.index.min().date()),
            "train_end": str(D.index.max().date()), "n": len(D), "freq": dec.freq,
            "base_rate": float(y.mean()), "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    stem = f"{dec.key}__{instrument}"
    joblib.dump({"model": m, "meta": meta}, model_dir() / f"{stem}.joblib")
    (model_dir() / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    return {"meta": meta, "importance": imp}


def load_model(dec_key: str, instrument: str):
    p = model_dir() / f"{dec_key}__{instrument}.joblib"
    return joblib.load(p) if p.exists() else None


def seller_simulation(P: pd.DataFrame, model: str, ret: pd.Series, cap: int = 4) -> dict:
    """One unit produced per period; sell all stock when the model says 'sell now' or storage
    is full; prices at decision time. Compared with selling every period."""
    px = np.exp(ret.fillna(0).cumsum()).reindex(P.index)
    p, inv, val, q = P[model].values, 0, 0.0, 0
    for i, price in enumerate(px.values):
        inv += 1
        if p[i] >= 0.5 or inv >= cap or i == len(px) - 1:
            val += inv * price
            q += inv
            inv = 0
    timed, uniform = val / q, float(px.mean())
    return {"avg_price_timed": timed, "avg_price_uniform": uniform, "improvement_pct": (timed / uniform - 1) * 100}


def buyer_simulation(P: pd.DataFrame, model: str, ret: pd.Series, cap: int = 4) -> dict:
    """One unit needed per period; when the model says 'buy now' stock is filled to `cap`."""
    px = np.exp(ret.fillna(0).cumsum()).reindex(P.index)
    p, stock, val, q = P[model].values, 0, 0.0, 0
    for i, price in enumerate(px.values):
        if stock == 0:
            val += price
            q += 1
            stock = 1
        if p[i] >= 0.5 and stock < cap:
            val += (cap - stock) * price
            q += cap - stock
            stock = cap
        stock -= 1
    timed, uniform = val / q, float(px.mean())
    return {"avg_price_timed": timed, "avg_price_uniform": uniform, "improvement_pct": (1 - timed / uniform) * 100}
