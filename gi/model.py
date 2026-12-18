"""Knowledge engine, part 2: one model per (decision, instrument) that chooses among the
decision's options (two or three, see decisions.py).

Features (known at the end of period t), in three groups
  news_    MSI of the instrument and its recent history (weekly lags 0-2 and 4-period sum, or
           daily lags 0-9 and 10-day sum), surprise relative to the trailing 26 periods, the
           MSI recomputed with time-aware source weights (gi.signal), MSI of all news, Risk Index,
           coverage, signed theme signals, GDELT volume and tone
  px_      last change, short and long momentum, volatility, distance from the one-year mean;
           for an instrument with a world-market context (config.CONTEXT_OF, e.g. CBOT wheat
           for Romanian wheat) the context's last change, momentum and the spread between the
           two (both groups are given to the no-news baseline too)
  season_  two harmonics of the day of the year
Instruments that reuse a primary instrument's news (config.SIGNAL_OF, e.g. CBOT wheat) read
that instrument's news columns. Periods whose news collection is incomplete are missing
(engine.coverage_mask) and are left out of training and testing.
Label     index of the option whose outcome band the realised outcome falls into.
Protocol  nested, purged walk-forward. Outer: expanding window, initial 104 weeks / 500 days,
          refit every 13 weeks / 60 days; the last h periods before each test block are purged.
          Inner: hyperparameters chosen on the outer training block only, by time-series
          cross-validation (3 folds, gap h) minimising multinomial log-loss. Class weights are
          balanced. All metrics are out-of-sample.
Methods   news-based: multinomial logistic regression on a compact specification fixed in advance
          (CORE news columns + CORE_CONTROLS price/context/season), gradient boosting on every
          feature, news only (ablation), news rule (sign of the signal); no-news baselines:
          majority option, momentum, prices & season (all price/season features), and the compact
          no-news twin (the logistic specification without its news columns).
Metrics   primary test of "does news help": paired log-loss of the compact logistic model vs its
          no-news twin (moving-block bootstrap, one-sided, Benjamini-Hochberg). Validated on the
          demo data: the planted effect is found for all return decisions up to two weeks (q<0.001)
          and nothing is found when the news is shifted by half a year (placebo).
          Reported as well: balanced accuracy (chance = 1 / number of options), accuracy of
          confident calls, paired bootstrap of balanced accuracy against the best no-news baseline.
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

from .config import CONTEXT_OF, model_dir, signal_of
from .decisions import Decision
from .prices import daily_panel

MODELS = ["Logistic regression", "Gradient boosting"]
NEWS_RULE = "News rule (sign of signal)"
NEWS_ONLY = "News only (ablation)"
PRICE_SEASON = "Prices & season (no news)"
PRICE_CORE = "Prices & season, compact (no news)"
BASELINES = ["Majority baseline", "Momentum baseline", PRICE_SEASON, PRICE_CORE]
CONF_MARGIN = 0.20  # a call is "confident" when the chosen option leads the runner-up by >= 20 points
                    # (two options: probability >= 60%); fixed in advance
GRIDS = {
    "Logistic regression": [{"l1_ratio": r, "alpha": a} for r in (0.0, 1.0) for a in (1.0, 10.0, 50.0, 200.0)],
    "Gradient boosting": [{"max_depth": d, "learning_rate": 0.05} for d in (2, 3)],
}
SCHEDULE = {"W": {"initial": 104, "min_initial": 52, "step": 13},
            "D": {"initial": 500, "min_initial": 250, "step": 60}}
GROUPS = {"news": "news_", "price": "px_", "season": "season_"}


def group_cols(cols, *groups) -> list[str]:
    return [c for c in cols if any(c.startswith(GROUPS[g]) for g in groups)]


# Compact specification of the logistic model, fixed in advance (not selected on the data): the
# hypothesis variable (the instrument's news signal and its recent history) plus core price
# controls. With 100-300 training periods a model given all ~27 features overfits and loses the
# signal (demo positive control: news-signal correlation 0.49 with next-week return, yet the
# full-feature model stayed at the no-news level). Gradient boosting keeps every feature; the
# no-news twin (PRICE_CORE) is the same compact model without the news columns, so "does news
# help" is tested on equal model size; the full-feature no-news model remains a baseline too.
CORE = {
    ("return", "W"): ["news_msi", "news_msi_l1", "news_msi_sum4", "news_msi_w"],
    ("return", "D"): ["news_msi_l0", "news_msi_l1", "news_msi_l2", "news_msi_l3", "news_msi_sum10", "news_msi_w"],
    ("volatility", "W"): ["news_risk", "news_coverage", "news_msi_sum4", "news_msi_all"],
    ("volatility", "D"): ["news_risk", "news_coverage", "news_msi_sum10", "news_msi_all"],
}
CORE_CONTROLS = ["px_ret_l0", "px_mom_short", "px_mom_long", "px_vol",
                 "px_ctx_ret_l0", "px_ctx_mom_short", "px_ctx_spread", "season_sin1", "season_cos1"]


def core_cols(cols, outcome: str, freq: str, news: bool = True) -> list[str]:
    """Compact specification: core news columns (unless news=False) + core price/season controls,
    including the world-market context of a Romanian instrument (config.CONTEXT_OF)."""
    want = (CORE[(outcome, freq)] if news else []) + CORE_CONTROLS
    return [c for c in want if c in cols]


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
    sig = signal_of(instrument)
    own = panel.get(f"MSI_{sig}", pd.Series(0.0, index=panel.index))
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
    for col, name in (("STCONF", "news_story_confirmed"), ("STDISP", "news_story_disputed"),
                      ("STNEW", "news_story_new")):
        v = panel.get(f"{col}_{sig}", pd.Series(0.0, index=panel.index))
        X[name] = v.rolling(5 if daily else 2, min_periods=1).sum()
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
    # windows tolerate missing reports (weekly physical prices): half the window must be present
    X["px_mom_short"] = r.rolling(short, min_periods=max(2, short // 2)).sum()
    X["px_mom_long"] = r.rolling(long_, min_periods=long_ // 2).sum()
    X["px_vol"] = r.rolling(long_, min_periods=long_ // 2).std()
    X["px_dev_year"] = lvl - lvl.rolling(year, min_periods=year // 2).mean()
    ctx = CONTEXT_OF.get(instrument)
    if ctx and ctx in ret:
        c = ret[ctx].reindex(X.index)
        X["px_ctx_ret_l0"] = c.fillna(0)
        X["px_ctx_mom_short"] = c.rolling(short, min_periods=1).sum()
        # spread: own change minus world-market change over the long window (catch-up / basis)
        X["px_ctx_spread"] = (r.rolling(long_, min_periods=long_ // 2).sum()
                              - c.rolling(long_, min_periods=long_ // 2).sum())
    # the current period must have complete news (NaN otherwise: dropped); for earlier periods
    # whose collection is incomplete the lagged news is unknown and counts as none
    lagged = [c for c in X.columns if c.startswith("news_") and c not in ("news_msi", "news_msi_l0", "news_msi_all")]
    X[lagged] = X[lagged].where(own.notna(), np.nan).fillna(0).where(own.notna())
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
    """Option index per period: the outcome band the realised outcome falls into."""
    cuts = dec.cuts if dec.outcome == "return" else [np.nanpercentile(train_o, c) for c in dec.cuts]
    return np.digitize(o, cuts).astype(int)


def _proba(m, X: np.ndarray, K: int) -> np.ndarray:
    """Probabilities for all K options, also when an option never occurred in training."""
    out = np.zeros((len(X), K))
    out[:, np.asarray(m.classes_, int)] = m.predict_proba(X)
    return out


def _onehot(c, K: int) -> np.ndarray:
    return np.eye(K)[np.asarray(c, int)]


def _tune(name: str, X: np.ndarray, y: np.ndarray, gap: int, K: int = 2) -> dict:
    grid = GRIDS.get(name if name in GRIDS else "Logistic regression")
    if len(grid) == 1 or len(y) < 60:
        return grid[0]
    best, best_loss = grid[0], np.inf
    for hp in grid:
        losses = []
        for tr, va in TimeSeriesSplit(n_splits=3, gap=gap).split(X):
            if len(set(y[tr])) < 2:
                continue
            p = _proba(_make(name, hp).fit(X[tr], y[tr]), X[va], K)
            losses.append(log_loss(y[va], np.clip(p, 1e-4, 1), labels=list(range(K))))
        if losses and np.mean(losses) < best_loss:
            best, best_loss = hp, float(np.mean(losses))
    return best


# ---- prediction table: one column per method and option ("<method>#<k>")
def probs(P: pd.DataFrame, name: str) -> np.ndarray:
    cols = sorted([c for c in P.columns if c.startswith(name + "#")], key=lambda c: int(c.rsplit("#", 1)[1]))
    return P[cols].values


def pred(P: pd.DataFrame, name: str) -> np.ndarray:
    return probs(P, name).argmax(1)


def margin(pr: np.ndarray) -> np.ndarray:
    """Lead of the chosen option over the runner-up."""
    s = np.sort(pr, axis=1)
    return s[:, -1] - s[:, -2]


def methods(P: pd.DataFrame) -> list[str]:
    return [m for m in ALL_METHODS if f"{m}#0" in P]


def walk_forward(dec: Decision, X: pd.DataFrame, o: pd.Series, tune: bool = True, msi_w_at=None):
    """Nested, purged, expanding-window walk-forward. `msi_w_at(cutoff)` returns the news signal
    weighted with source weights learned only from outcomes known before `cutoff`."""
    K = dec.K
    D = X.join(o.rename("outcome")).dropna(subset=["outcome"]).dropna()
    feats = [c for c in D.columns if c != "outcome"]
    core = core_cols(feats, dec.outcome, dec.freq)
    sets = {"Logistic regression": core, "Gradient boosting": feats,
            NEWS_ONLY: group_cols(core, "news"), PRICE_SEASON: group_cols(feats, "price", "season"),
            PRICE_CORE: core_cols(feats, dec.outcome, dec.freq, news=False)}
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
        y_tr = _label(dec, O[:tr_end], O[:tr_end])
        y_te = _label(dec, O[te], O[:tr_end])
        n = len(y_te)
        prior = np.bincount(y_tr, minlength=K) / len(y_tr)
        pr = {}
        for name, cols in sets.items():
            idx = [feats.index(c) for c in cols]
            if len(set(y_tr)) < 2 or not idx:
                pr[name] = np.tile(prior, (n, 1))
                continue
            Ftr, Fte = Fall[:tr_end][:, idx], Fall[te][:, idx]
            kind = "Gradient boosting" if name == "Gradient boosting" else "Logistic regression"
            if tune and (bno % 2 == 0 or name not in hps):   # re-tune every second block
                hps[name] = _tune(kind, Ftr, y_tr, h, K)
            hp = hps.get(name, {})
            chosen.append({"model": name, "block_start": str(D.index[start].date()), **hp})
            pr[name] = _proba(_make(kind, hp).fit(Ftr, y_tr), Fte, K)
        major = int(prior.argmax())
        pr["Majority baseline"] = _onehot(np.full(n, major), K)
        if dec.outcome == "return":
            r0 = D["px_ret_l0"].values[te]
            msi = D["news_msi_sum10" if dec.freq == "D" else "news_msi"].values[te]
            pr["Momentum baseline"] = _onehot(np.where(r0 > 0, K - 1, 0), K)
            pr[NEWS_RULE] = _onehot(np.where(msi > 0, K - 1, np.where(msi < 0, 0, major)), K)
        else:
            v, ri = D["px_vol"].values, D["news_risk"].values
            pr["Momentum baseline"] = _onehot(np.digitize(v[te], [np.nanpercentile(v[:tr_end], c) for c in dec.cuts]), K)
            pr[NEWS_RULE] = _onehot(np.digitize(ri[te], [np.nanpercentile(ri[:tr_end], c) for c in dec.cuts]), K)
        b = {"t": D.index[te], "y": y_te, "outcome": O[te]}
        for name, m in pr.items():
            for k in range(K):
                b[f"{name}#{k}"] = m[:, k]
        blocks.append(pd.DataFrame(b))
    if not blocks:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    P = pd.concat(blocks).set_index("t")
    return P, evaluate(P), pd.DataFrame(chosen)


ALL_METHODS = MODELS + [NEWS_ONLY, NEWS_RULE] + BASELINES


def _auc(y: np.ndarray, pr: np.ndarray) -> float:
    K = pr.shape[1]
    if len(set(y)) < 2 or len(np.unique(np.round(pr, 6))) <= 2:
        return np.nan
    try:
        if K == 2:
            return float(roc_auc_score(y, pr[:, 1]))
        if len(set(y)) < K:
            return np.nan
        return float(roc_auc_score(y, pr / pr.sum(1, keepdims=True), multi_class="ovr", labels=list(range(K))))
    except ValueError:
        return np.nan


def evaluate(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y = P["y"].values
    for name in methods(P):
        pr = probs(P, name)
        K = pr.shape[1]
        hard = pr.argmax(1)
        conf = margin(pr) >= CONF_MARGIN
        rows.append({
            "model": name, "uses_news": name not in BASELINES, "n": len(P), "options": K, "chance": 1 / K,
            "accuracy": accuracy_score(y, hard), "balanced_accuracy": balanced_accuracy_score(y, hard),
            "macro_f1": f1_score(y, hard, average="macro", labels=list(range(K)), zero_division=0),
            "auc": _auc(y, pr),
            "brier": float(np.mean(((pr - _onehot(y, K)) ** 2).sum(1))),
            "confident_share": float(conf.mean()),
            "confident_accuracy": float((hard[conf] == y[conf]).mean()) if conf.any() else np.nan,
        })
    return pd.DataFrame(rows)


def _blocks(T, block, rng):
    starts = np.arange(T - block + 1)
    return np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, T // block + 1)])[:T]


def paired_test(P: pd.DataFrame, model: str, baseline: str, n: int = 1000, block: int = 4, seed: int = 0) -> dict:
    """H0: balanced accuracy(model) <= balanced accuracy(baseline). Moving-block bootstrap of the
    paired difference; one-sided p-value from the centred bootstrap distribution."""
    rng = np.random.default_rng(seed)
    y = P["y"].values
    a, b = pred(P, model), pred(P, baseline)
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


def paired_logloss_test(P: pd.DataFrame, model: str, baseline: str, n: int = 1000, block: int = 4,
                        seed: int = 0) -> dict:
    """Primary test of "does news help": H0: mean log-loss(model) >= mean log-loss(baseline), on the
    same out-of-sample periods. Log-loss is a proper scoring rule for the predicted probabilities
    and far less noisy than the accuracy of the top option (demo positive control: news lowers the
    compact model's log-loss consistently while the 3-option balanced accuracy moves by +-5 points
    with a single added feature). Moving-block bootstrap of the per-period loss difference;
    one-sided p-value. diff > 0 means the model's loss is lower (better)."""
    rng = np.random.default_rng(seed)
    y = P["y"].values.astype(int)
    T = len(y)
    if T < 3 * block:
        return {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan}
    pa, pb = np.clip(probs(P, model), 1e-4, 1), np.clip(probs(P, baseline), 1e-4, 1)
    d = -np.log(pb[np.arange(T), y]) + np.log(pa[np.arange(T), y])   # loss(baseline) - loss(model)
    obs = float(d.mean())
    boots = np.array([d[_blocks(T, block, rng)].mean() for _ in range(n)])
    p = float(np.mean(boots - boots.mean() >= obs))
    return {"diff": obs, "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)),
            "p_value": p, "model": model, "baseline": baseline}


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
    y, pr = P["y"].values, probs(P, model)
    T = len(y)
    if T < 2 * block:
        return {}
    accs, aucs = [], []
    for _ in range(n):
        idx = _blocks(T, block, rng)
        if len(set(y[idx])) < 2:
            continue
        accs.append(balanced_accuracy_score(y[idx], pr[idx].argmax(1)))
        a = _auc(y[idx], pr[idx])
        if np.isfinite(a):
            aucs.append(a)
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


def confidence(P: pd.DataFrame, model: str, p_now, width: float = 0.1) -> dict:
    """Empirical reliability of an answer: among past out-of-sample predictions that chose the
    same option with a similar probability (+-width), the share that was right."""
    p_now = np.asarray(p_now, float)
    pr = probs(P, model)
    k, top = int(p_now.argmax()), float(p_now.max())
    m = (pr.argmax(1) == k) & (np.abs(pr.max(1) - top) <= width)
    n = int(m.sum())
    hits = int((P["y"].values[m] == k).sum())
    lo, hi = wilson(hits, n)
    return {"similar_past_predictions": n, "hit_rate": hits / n if n else np.nan, "ci_low": lo, "ci_high": hi}


def calibration_table(P: pd.DataFrame, model: str, bins: int = 5) -> pd.DataFrame:
    """Reliability of the chosen option: its probability vs. how often it was right."""
    pr = probs(P, model)
    top, ok = pr.max(1), (pr.argmax(1) == P["y"].values)
    edges = np.linspace(1 / pr.shape[1], 1, bins + 1)
    b = np.clip(np.digitize(top, edges) - 1, 0, bins - 1)
    return pd.DataFrame([{"prob_bin": f"{edges[i]:.2f}-{edges[i + 1]:.2f}", "n": int((b == i).sum()),
                          "mean_predicted": float(top[b == i].mean()), "observed_frequency": float(ok[b == i].mean())}
                         for i in range(bins) if (b == i).any()])


def fit_final(dec: Decision, X: pd.DataFrame, o: pd.Series, instrument: str, name: str) -> dict:
    D = X.join(o.rename("outcome")).dropna()
    feats = [c for c in D.columns if c != "outcome"]
    if name == "Logistic regression":   # same compact specification as in walk_forward
        feats = core_cols(feats, dec.outcome, dec.freq)
    O = D["outcome"].values
    y = _label(dec, O, O)
    hp = _tune(name, D[feats].values, y, dec.horizon, dec.K)
    m = _make(name, hp).fit(D[feats].values, y)
    cuts = dec.cuts if dec.outcome == "return" else [float(np.nanpercentile(O, c)) for c in dec.cuts]
    imp = None
    if name == "Logistic regression":
        c = m[-1].coef_
        # positive: pushes towards the option of the highest outcome band (e.g. buy), negative: lowest
        imp = pd.DataFrame({"feature": feats, "std_coefficient": c[0] if len(c) == 1 else c[-1] - c[0]}).sort_values(
            "std_coefficient", key=np.abs, ascending=False)
    meta = {"decision": dec.key, "instrument": instrument, "model": name, "hyperparameters": hp,
            "features": feats, "options": dec.options, "cut_values": cuts, "train_start": str(D.index.min().date()),
            "train_end": str(D.index.max().date()), "n": len(D), "freq": dec.freq,
            "option_shares": (np.bincount(y, minlength=dec.K) / len(y)).round(4).tolist(),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    stem = f"{dec.key}__{instrument}"
    joblib.dump({"model": m, "meta": meta}, model_dir() / f"{stem}.joblib")
    (model_dir() / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    return {"meta": meta, "importance": imp}


def load_model(dec_key: str, instrument: str):
    p = model_dir() / f"{dec_key}__{instrument}.joblib"
    return joblib.load(p) if p.exists() else None


def seller_simulation(P: pd.DataFrame, model: str, ret: pd.Series, cap: int = 4) -> dict:
    """One unit produced per period; all stock is sold when the model chooses the option of the
    lowest outcome band (price falls) or storage is full. Compared with selling every period."""
    px = np.exp(ret.fillna(0).cumsum()).reindex(P.index)
    a, inv, val, q = pred(P, model), 0, 0.0, 0
    for i, price in enumerate(px.values):
        inv += 1
        if a[i] == 0 or inv >= cap or i == len(px) - 1:
            val += inv * price
            q += inv
            inv = 0
    timed, uniform = val / q, float(px.mean())
    return {"avg_price_timed": timed, "avg_price_uniform": uniform, "improvement_pct": (timed / uniform - 1) * 100}


def buyer_simulation(P: pd.DataFrame, model: str, ret: pd.Series, cap: int = 4) -> dict:
    """One unit needed per period; stock is filled to `cap` when the model chooses the option of
    the highest outcome band (price rises)."""
    px = np.exp(ret.fillna(0).cumsum()).reindex(P.index)
    a, stock, val, q = pred(P, model), 0, 0.0, 0
    K = probs(P, model).shape[1]
    for i, price in enumerate(px.values):
        if stock == 0:
            val += price
            q += 1
            stock = 1
        if a[i] == K - 1 and stock < cap:
            val += (cap - stock) * price
            q += cap - stock
            stock = cap
        stock -= 1
    timed, uniform = val / q, float(px.mean())
    return {"avg_price_timed": timed, "avg_price_uniform": uniform, "improvement_pct": (1 - timed / uniform) * 100}
