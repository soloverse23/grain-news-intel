"""Market data: real prices (download), import (CSV/XLSX), stored per instrument.

Real data (`download_real`)
  WHEAT, CORN, RAPESEED   Romanian physical prices, EUR/t, weekly, national average reported by
                          Romania to the European Commission (agri-food data portal API):
                          breadmaking (milling) wheat, feed maize, rapeseed (from mid-2021).
                          Each weekly price is dated on its publication day (the Thursday after
                          the reporting week), so no model input uses a price before it was known.
                          Isolated reporting spikes (a jump that reverses the next week, beyond
                          a robust threshold) are replaced by the local median and counted.
  CBOT_WHEAT, CBOT_CORN,  CBOT front-month continuous futures, daily settlement, US cents per
  CBOT_SOYBEANS           bushel (Yahoo Finance ZW=F, ZC=F, ZS=F). Daily-frequency decisions use
                          these; for the Romanian instruments they enter as world-market context.

The table `prices` holds date, close, instrument, source, unit. Weekly series are carried
forward on the business-day calendar for at most MAX_CARRY_DAYS, so a missing report is a gap,
not a flat price.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from . import store

EC_API = "https://api.tech.ec.europa.eu/agrifood/api"
EC_SERIES = {   # instrument -> (dataset, product field value, market preference)
    "WHEAT": ("cereal", "Breadmaking common wheat", ["National Average"]),
    "CORN": ("cereal", "Feed maize", ["National Average"]),
    "RAPESEED": ("oilseeds", "Rapeseed", ["National Average", "Not Defined"]),
}
# Weeks without a national average (Romania reports only regional prices from Aug 2026) use the
# mean of the four regional quotes. Over 2016-2026 that mean matches the national average
# (correlation 1.000, mean ratio 1.000), so no level adjustment is needed.
EC_REGIONAL_FALLBACK = {   # instrument -> (product field value, regional markets)
    "WHEAT": ("Milling wheat", ["Banat", "Constanta", "Muntenia", "Oltenia"]),
    "CORN": ("Feed maize", ["Banat", "Constanta", "Muntenia", "Oltenia"]),
}
YF_SERIES = {"CBOT_WHEAT": "ZW=F", "CBOT_CORN": "ZC=F", "CBOT_SOYBEANS": "ZS=F"}
PUBLICATION_LAG_DAYS = 4   # EC weekly prices: reporting week Mon-Sun, published the next Thursday
MAX_CARRY_DAYS = 16        # a weekly price is carried forward for at most this many calendar days
YF_PROXIES = {"WHEAT": "ZW=F", "CORN": "ZC=F"}   # legacy: CBOT as a proxy under the primary names


# ------------------------------------------------------------------ download
def _ec_year(dataset: str, year: int) -> list[dict]:
    url = (f"{EC_API}/{dataset}/prices?memberStateCodes=RO&beginDate=01/01/{year}"
           f"&endDate=31/12/{year}")
    import requests
    from .config import USER_AGENT
    r = requests.get(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT}, timeout=120)
    if r.status_code == 404:   # the API answers 404 when a year has no data
        return []
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else []


def _price_value(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace("€", "", regex=False).str.replace(",", ".", regex=False)
                         .str.strip(), errors="coerce")


def despike(s: pd.Series, window: int = 5, k: float = 4.0, min_jump: float = 0.08) -> tuple[pd.Series, int]:
    """Replace isolated spikes: |log p - rolling median| > max(k * MAD, min_jump) and the move
    reverses the next period (a reporting error rather than a market move)."""
    lp = np.log(s)
    med = lp.rolling(window, center=True, min_periods=3).median()
    dev = lp - med
    mad = (dev.abs().rolling(26, center=True, min_periods=8).median() * 1.4826).fillna(dev.abs().median())
    r = lp.diff()
    spike = (dev.abs() > np.maximum(k * mad, min_jump)) & (np.sign(r) != np.sign(r.shift(-1))) & \
            (r.abs() > min_jump) & (r.shift(-1).abs() > min_jump)
    out = s.copy()
    out[spike] = np.exp(med[spike])
    return out, int(spike.sum())


def ec_romania(start_year: int = 2016, end_year: int | None = None) -> tuple[pd.DataFrame, dict]:
    end_year = end_year or pd.Timestamp.today().year
    raw = {ds: [] for ds in {v[0] for v in EC_SERIES.values()}}
    for ds in raw:
        for y in range(start_year, end_year + 1):
            raw[ds] += _ec_year(ds, y)
    frames, notes = [], {}
    for inst, (ds, product, markets) in EC_SERIES.items():
        d = pd.DataFrame(raw[ds])
        if d.empty:
            continue
        pcol = "productName" if "productName" in d else "product"
        mcol = "marketName" if "marketName" in d else "market"
        d = d[(d[pcol] == product) & d[mcol].isin(markets)].copy()
        d["v"] = _price_value(d["price"])
        d["end"] = pd.to_datetime(d["endDate"], dayfirst=True)
        d["pref"] = d[mcol].map({m: i for i, m in enumerate(markets)})
        d = d.dropna(subset=["v"]).sort_values(["end", "pref"])
        d = d[d["pref"] == d.groupby("end")["pref"].transform("min")]
        s = d.groupby("end")["v"].mean().sort_index()
        n_regional = 0
        if inst in EC_REGIONAL_FALLBACK:
            rp, rm = EC_REGIONAL_FALLBACK[inst]
            r = pd.DataFrame(raw[ds])
            r = r[(r[pcol] == rp) & r[mcol].isin(rm)].copy()
            r["v"] = _price_value(r["price"])
            r["end"] = pd.to_datetime(r["endDate"], dayfirst=True)
            reg = r.dropna(subset=["v"]).groupby("end")["v"].mean()
            reg = reg[~reg.index.isin(s.index)]
            n_regional = len(reg)
            s = pd.concat([s, reg]).sort_index()
        s, n_spikes = despike(s)
        pub = s.index + pd.Timedelta(days=PUBLICATION_LAG_DAYS)
        frames.append(pd.DataFrame({"date": pub, "close": s.values, "instrument": inst,
                                    "source": f"European Commission agri-food portal: {product}, Romania, "
                                              f"{' / '.join(markets[:1])}, weekly, dated at publication"
                                              + (f"; {n_regional} weeks without a national average use the mean "
                                                 f"of the 4 regional quotes" if n_regional else ""),
                                    "unit": "EUR/t"}))
        notes[inst] = {"weeks": len(s), "spikes_replaced": n_spikes, "regional_mean_weeks": n_regional,
                       "first": str(s.index.min().date()), "last": str(s.index.max().date())}
    return (pd.concat(frames) if frames else pd.DataFrame()), notes


def cbot(start: str = "2016-01-01") -> pd.DataFrame:
    import yfinance as yf
    frames = []
    for inst, tick in YF_SERIES.items():
        h = yf.download(tick, start=start, progress=False, auto_adjust=False)
        if h.empty:
            continue
        close = h["Close"].squeeze().dropna()
        frames.append(pd.DataFrame({"date": close.index, "close": close.values, "instrument": inst,
                                    "source": f"Yahoo Finance {tick}: CBOT front-month continuous futures, daily",
                                    "unit": "USc/bu"}))
    if not frames:
        raise RuntimeError("no CBOT data returned")
    return pd.concat(frames)


def download_real(start: str = "2016-01-01", replace_all: bool = True) -> dict:
    """Romanian physical prices (EC) + CBOT futures. replace_all drops every other price series
    (e.g. synthetic demo prices) so no mixed data remains."""
    ec, notes = ec_romania(int(start[:4]))
    cb = cbot(start)
    new = pd.concat([ec, cb])
    if replace_all:
        store.drop("prices")
    _save(new)
    notes.update({i: {"days": int((cb["instrument"] == i).sum())} for i in cb["instrument"].unique()})
    store.log_run("prices", {"download": notes})
    return notes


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
    out["unit"] = ""
    return _save(out)


def download_proxies(start: str = "2021-06-01") -> pd.DataFrame:
    """Legacy: CBOT futures stored under the primary names. Prefer download_real."""
    import yfinance as yf
    frames = []
    for inst, tick in YF_PROXIES.items():
        h = yf.download(tick, start=start, progress=False, auto_adjust=False)
        if h.empty:
            continue
        close = h["Close"].squeeze()
        frames.append(pd.DataFrame({"date": close.index, "close": close.values,
                                    "instrument": inst, "source": f"yfinance:{tick} (CBOT proxy)", "unit": "USc/bu"}))
    if not frames:
        raise RuntimeError("no data returned")
    return _save(pd.concat(frames))


def _save(new: pd.DataFrame) -> pd.DataFrame:
    old = store.read("prices")
    if not old.empty:
        old = old[~old["instrument"].isin(new["instrument"].unique())]
        if "unit" not in old:
            old["unit"] = ""
    new = new.copy()
    new["date"] = pd.to_datetime(new["date"]).dt.date.astype(str)
    allp = pd.concat([old, new]).sort_values(["instrument", "date"])
    store.write(allp, "prices")
    return allp


# ------------------------------------------------------------------ access
def load() -> pd.DataFrame:
    p = store.read("prices")
    if p.empty:
        return p
    p["date"] = pd.to_datetime(p["date"])
    if "unit" not in p:
        p["unit"] = ""
    return p


def native_freq(p: pd.DataFrame) -> dict:
    """'D' for daily-traded series, 'W' for weekly reports (median gap between observations)."""
    out = {}
    for inst, g in p.groupby("instrument"):
        gap = pd.Series(sorted(g["date"].unique())).diff().dt.days.median()
        out[inst] = "W" if gap and gap > 3 else "D"
    return out


def info(p: pd.DataFrame) -> pd.DataFrame:
    """One row per instrument: source, unit, frequency, coverage, whether it is synthetic."""
    if p.empty:
        return pd.DataFrame()
    fq = native_freq(p)
    g = p.groupby("instrument").agg(source=("source", "first"), unit=("unit", "first"), first=("date", "min"),
                                    last=("date", "max"), n=("close", "size"))
    g["freq"] = g.index.map(fq)
    g["synthetic"] = g["source"].str.contains("demo", case=False)
    return g.reset_index()


def is_real(p: pd.DataFrame) -> bool:
    return not p.empty and not p["source"].str.contains("demo", case=False).any()


def daily_panel(p: pd.DataFrame) -> pd.DataFrame:
    """Business-day panel of closes. Daily series: carried over holidays; weekly series: the last
    published price, carried for at most MAX_CARRY_DAYS (then missing)."""
    raw = p.pivot_table(index="date", columns="instrument", values="close").sort_index()
    if raw.empty:
        return raw
    idx = pd.date_range(raw.index.min(), raw.index.max(), freq="B")
    full = raw.reindex(raw.index.union(idx))
    out = full.ffill()
    obs_date = pd.DataFrame({c: full.index.where(full[c].notna()) for c in full.columns}, index=full.index).ffill()
    age = pd.DataFrame({c: (full.index - pd.DatetimeIndex(obs_date[c])).days for c in full.columns}, index=full.index)
    out = out.where(age <= MAX_CARRY_DAYS)
    return out.reindex(idx)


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
