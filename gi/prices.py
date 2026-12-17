"""Market data: import (CSV/XLSX) or download, stored as daily closes per instrument.

Instruments used by the analysis: WHEAT, CORN, RAPESEED (any symbol may be imported;
the commodity -> instrument mapping lives in config.INSTRUMENT_FOR_COMMODITY).
Recommended source: Euronext/MATIF settlement prices (milling wheat EBM, corn EMA,
rapeseed ECO). CBOT continuous futures can be downloaded as a proxy.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from . import store

YF_PROXIES = {"WHEAT": "ZW=F", "CORN": "ZC=F"}


def import_prices(data: bytes, name: str, instrument: str) -> pd.DataFrame:
    df = pd.read_excel(io.BytesIO(data)) if name.lower().endswith(("xlsx", "xls")) else pd.read_csv(io.BytesIO(data))
    cols = {c.lower().strip(): c for c in df.columns}
    dc = next(cols[c] for c in cols if c in ("date", "time", "day", "trade date"))
    pc = next((cols[c] for c in cols if c in ("close", "settle", "settlement", "price", "last", "adj close")),
              df.columns[1])
    out = pd.DataFrame({"date": pd.to_datetime(df[dc], errors="coerce", dayfirst=False),
                        "close": pd.to_numeric(df[pc], errors="coerce")}).dropna()
    out["instrument"] = instrument.upper()
    out["source"] = f"import:{name}"
    return _save(out)


def download_proxies(start: str = "2021-06-01") -> pd.DataFrame:
    import yfinance as yf
    frames = []
    for inst, tick in YF_PROXIES.items():
        h = yf.download(tick, start=start, progress=False, auto_adjust=False)
        if h.empty:
            continue
        close = h["Close"].squeeze()
        frames.append(pd.DataFrame({"date": close.index, "close": close.values,
                                    "instrument": inst, "source": f"yfinance:{tick} (CBOT proxy)"}))
    if not frames:
        raise RuntimeError("no data returned")
    return _save(pd.concat(frames))


def _save(new: pd.DataFrame) -> pd.DataFrame:
    old = store.read("prices")
    if not old.empty:
        old = old[~old["instrument"].isin(new["instrument"].unique())]
    new = new.copy()
    new["date"] = pd.to_datetime(new["date"]).dt.date.astype(str)
    allp = pd.concat([old, new]).sort_values(["instrument", "date"])
    store.write(allp, "prices")
    return allp


def load() -> pd.DataFrame:
    p = store.read("prices")
    if p.empty:
        return p
    p["date"] = pd.to_datetime(p["date"])
    return p


def daily_panel(p: pd.DataFrame) -> pd.DataFrame:
    return p.pivot_table(index="date", columns="instrument", values="close").sort_index().ffill()


def weekly_returns(p: pd.DataFrame) -> pd.DataFrame:
    px = daily_panel(p).resample("W-FRI").last()
    return np.log(px).diff()


def forward_returns(p: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Per publication date and commodity: log return from the last close before the
    publication date to the close `horizon` trading days later."""
    from .config import INSTRUMENT_FOR_COMMODITY
    px = daily_panel(p)
    lp = np.log(px)
    rows = []
    dates = pd.date_range(px.index.min(), px.index.max(), freq="D")
    for comm, inst in INSTRUMENT_FOR_COMMODITY.items():
        if inst not in lp.columns:
            continue
        s = lp[inst].dropna()
        idx = s.index
        pos = np.searchsorted(idx.values, dates.values, side="left")  # first trading day >= date
        before = np.clip(pos - 1, 0, len(idx) - 1)
        after = np.clip(pos + horizon - 1, 0, len(idx) - 1)
        ok = (pos > 0) & (pos + horizon - 1 < len(idx))
        r = np.where(ok, s.values[after] - s.values[before], np.nan)
        rows.append(pd.DataFrame({"date": dates.date.astype(str), "impact_commodity": comm, "fwd_ret": r}))
    return pd.concat(rows) if rows else pd.DataFrame(columns=["date", "impact_commodity", "fwd_ret"])
