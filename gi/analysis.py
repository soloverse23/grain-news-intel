"""Knowledge engine, part 1: does the quantified news relate to the market?

E1  Lead-lag correlation   corr(MSI_w, r_{w+k}), k = -4..+4 weeks
                           k > 0: news precedes price moves; k < 0: prices move first.
E2  Event study            mean abnormal returns around publication of strong signals,
                           constant-mean model, estimation window [-60,-11] trading days.
E3  Granger causality      MSI -> returns and returns -> MSI (F-test, lags 1-4).
E4  Risk and volatility    Spearman corr(RI_w, realised volatility over weeks w+1..w+4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import signal_of
from .prices import daily_panel, weekly_returns


def lead_lag(panel: pd.DataFrame, wret: pd.DataFrame, instrument: str, max_lag: int = 4) -> pd.DataFrame:
    x = panel.get(f"MSI_{signal_of(instrument)}")
    if x is None or instrument not in wret:
        return pd.DataFrame()
    j = pd.concat([x.rename("msi"), wret[instrument].rename("r")], axis=1)   # full calendar: shifts are in time
    rows = []
    for k in range(-max_lag, max_lag + 1):
        y = j["r"].shift(-k)
        m = pd.concat([j["msi"], y], axis=1).dropna()
        if len(m) < 10:
            continue
        r, p = stats.pearsonr(m.iloc[:, 0], m.iloc[:, 1])
        rs, ps = stats.spearmanr(m.iloc[:, 0], m.iloc[:, 1])
        rows.append({"lag_weeks": k, "pearson_r": r, "p_value": p, "spearman_rho": rs,
                     "spearman_p": ps, "n": len(m)})
    return pd.DataFrame(rows)


def event_study(d: pd.DataFrame, prices: pd.DataFrame, instrument_of, min_intensity: int = 2,
                window: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """d: article frame with date, signal, intensity, impact_commodity. Returns
    (mean path per direction, window tests)."""
    px = daily_panel(prices)
    lr = np.log(px).diff()
    ev = d[(d["intensity"] >= min_intensity) & (d["signal"] != 0)].copy()
    paths = {"bullish": [], "bearish": []}
    for _, e in ev.iterrows():
        inst = instrument_of.get(e["impact_commodity"])
        if inst not in lr:
            continue
        s = lr[inst].dropna()
        t0 = s.index.searchsorted(pd.Timestamp(e["date"]))
        if t0 - 60 < 0 or t0 + window >= len(s):
            continue
        mu = s.iloc[t0 - 60:t0 - 10].mean()
        ar = s.iloc[t0 - window:t0 + window + 1].values - mu
        paths["bullish" if e["signal"] > 0 else "bearish"].append(ar)
    days = np.arange(-window, window + 1)
    path_rows, tests = [], []
    for direction, arr in paths.items():
        if not arr:
            continue
        A = np.vstack(arr)
        car = A.cumsum(1)
        for i, t in enumerate(days):
            path_rows.append({"direction": direction, "day": int(t), "mean_AR": A[:, i].mean(),
                              "mean_CAR": car[:, i].mean(), "n_events": len(A)})
        for name, (a, b) in {"pre [-5,-1]": (-5, -1), "event [0,+1]": (0, 1),
                             "post [+2,+5]": (2, 5), "post [+1,+10]": (1, 10)}.items():
            w = A[:, (days >= a) & (days <= b)].sum(1)
            t, p = stats.ttest_1samp(w, 0.0)
            tests.append({"direction": direction, "window": name, "mean_CAR": w.mean(),
                          "t_stat": t, "p_value": p, "n_events": len(w)})
    return pd.DataFrame(path_rows), pd.DataFrame(tests)


def granger(panel: pd.DataFrame, wret: pd.DataFrame, instrument: str, maxlag: int = 4) -> pd.DataFrame:
    from statsmodels.tsa.stattools import grangercausalitytests
    x = panel.get(f"MSI_{signal_of(instrument)}")
    if x is None or instrument not in wret:
        return pd.DataFrame()
    j = pd.concat([wret[instrument].rename("r"), x.rename("msi")], axis=1)
    ok = j.notna().all(axis=1)
    run = (ok != ok.shift()).cumsum()[ok]            # longest gap-free stretch: lags must be contiguous
    if run.empty:
        return pd.DataFrame()
    j = j.loc[run[run == run.value_counts().idxmax()].index]
    if len(j) < 5 * maxlag:
        return pd.DataFrame()
    rows = []
    for direction, cols in {"MSI -> returns": ["r", "msi"], "returns -> MSI": ["msi", "r"]}.items():
        res = grangercausalitytests(j[cols], maxlag=maxlag)
        for lag, r in res.items():
            f, p = r[0]["ssr_ftest"][:2]
            rows.append({"hypothesis": direction, "lag": lag, "F": f, "p_value": p})
    return pd.DataFrame(rows)


def risk_volatility(panel: pd.DataFrame, prices: pd.DataFrame, instrument: str, ahead: int = 4) -> dict:
    px = daily_panel(prices)
    if instrument not in px:
        return {}
    lr = np.log(px[instrument]).diff()
    vol = lr.rolling(5).std().resample("W-FRI").last() * np.sqrt(252)
    fwd = sum(vol.shift(-k) for k in range(1, ahead + 1)) / ahead
    j = pd.concat([panel["RI"], fwd.rename("fwd_vol")], axis=1).dropna()
    if len(j) < 10:
        return {}
    rho, p = stats.spearmanr(j["RI"], j["fwd_vol"])
    hi = j[j["RI"] >= j["RI"].quantile(0.8)]["fwd_vol"].mean()
    lo = j[j["RI"] <= j["RI"].quantile(0.5)]["fwd_vol"].mean()
    return {"spearman_rho": rho, "p_value": p, "n_weeks": len(j),
            "fwd_vol_high_risk_weeks": hi, "fwd_vol_low_risk_weeks": lo, "frame": j}


def lead_corr_matrix(panel: pd.DataFrame, wret: pd.DataFrame, instrument: str, lags=(0, 1, 2, 3, 4)) -> pd.DataFrame:
    """Pearson r between each news variable in week w and the return in week w+k."""
    if instrument not in wret:
        return pd.DataFrame()
    r = wret[instrument].reindex(panel.index)
    sig = signal_of(instrument)
    cols = [c for c in panel.columns if c in (f"MSI_{sig}", f"MSI_top_{sig}", "MSI_all", "RI",
                                               "articles", "coverage")
            or c.startswith(("CAT_", "GDELT_"))]
    out = {}
    for c in cols:
        x = panel[c]
        if not x.std() > 0:
            continue
        out[c] = {f"week +{k}": x.corr(r.shift(-k)) for k in lags}
    return pd.DataFrame(out).T
