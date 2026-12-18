"""Step 10: is the system effective? Two headline metrics.

Big price moves
  For each instrument, r10(t) = log price change over the next MOVE_DAYS trading days. Days with
  |r10| in the top (100 - MOVE_PCT)% are candidate moves; non-overlapping episodes are taken in
  order of size. An episode starts at t0 and ends at t1 = t0 + MOVE_DAYS. The market has *shown*
  the move on the recognition day tR: the first day on which half of the final move has happened.

1. Early-warning lead (trading days)
  A move is *warned* when a new story on the same instrument pointing the same way was
  published between t0 - PRE_DAYS and tR (exclusive). Lead = trading days from the earliest such
  story to tR. Reported per news category: share of moves warned (coverage), median lead, and
  the share of strong stories (intensity >= 2) that were followed by a big move their way within
  MOVE_DAYS (alarms that came true), next to the share expected by chance.
  Dependence check: the same coverage computed with stories pointing the *opposite* way. If the
  news carries information, right-way coverage is clearly above wrong-way coverage.

2. Agility gain (trading days)
  On out-of-sample dates (replay of the 5-day decision, model frozen at the cutoff), for each big
  move: for how many trading days before the market showed it (tR) the decision had been giving
  the right option (hedge before a fall, long before a rise) without interruption. Computed for
  the news-based model and for the same model without news (prices & season); agility gain =
  difference. A model that is still wrong on the day before tR scores minus the days until it
  first gives the right option. Also: share of right answers on each day from 10 days before to
  5 days after tR, for both models. Headline: the first day relative to tR on which that share
  reaches RELIABLE (75%), with news and without; agility gain = the difference in days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import INSTRUMENT_FOR_COMMODITY, signal_of
from .prices import daily_panel

MOVE_DAYS = 10
MOVE_PCT = 85
PRE_DAYS = 5
RELIABLE = 0.75   # a decision is 'reliable' from the day >= 75% of moves get the right option


def episodes(px: pd.Series, days: int = MOVE_DAYS, pct: float = MOVE_PCT) -> tuple[pd.DataFrame, float]:
    lp = np.log(px.dropna())
    r = (lp.shift(-days) - lp).dropna()
    thr = float(np.nanpercentile(r.abs(), pct))
    cand = r[r.abs() >= thr].abs().sort_values(ascending=False)
    pos = {t: i for i, t in enumerate(lp.index)}
    taken, rows = [], []
    for t in cand.index:
        i = pos[t]
        if any(abs(i - j) < days for j in taken):
            continue
        taken.append(i)
        sgn = int(np.sign(r[t]))
        path = sgn * (lp.values[i + 1:i + days + 1] - lp.values[i])
        k = int(np.argmax(path >= 0.5 * abs(r[t])))
        rows.append({"t0": t, "i0": i, "iR": i + 1 + k, "tR": lp.index[i + 1 + k], "i1": i + days,
                     "t1": lp.index[i + days], "dir": sgn, "move_pct": float(r[t] * 100)})
    return pd.DataFrame(rows).sort_values("t0").reset_index(drop=True), thr * 100


def _story_starts(ev: pd.DataFrame) -> pd.DataFrame:
    s = ev[(ev["new_story"] == 1) & (ev["signal"] != 0)].copy()
    if "inst" not in s:
        s["inst"] = s["impact_commodity"].map(INSTRUMENT_FOR_COMMODITY).fillna("WHEAT")
    s["dir"] = np.sign(s["signal"]).astype(int)
    return s


def early_warning(ev: pd.DataFrame, prices: pd.DataFrame, instruments: list[str],
                  covered: pd.Series | None = None) -> dict:
    """Per move: warned or not, lead and category of the earliest right-way story; per category
    summary; right-way vs wrong-way coverage."""
    P = daily_panel(prices)
    st_all = _story_starts(ev)
    moves, alarms, thrs = [], [], {}
    for inst in instruments:
        if inst not in P:
            continue
        px = P[inst].dropna()
        ep, thrs[inst] = episodes(px)
        if covered is not None and len(ep):   # only moves whose news window was fully collected
            ok = covered.reindex(px.index).fillna(False).astype(bool).values
            ep = ep[[bool(ok[max(i - PRE_DAYS, 0):j].all()) for i, j in zip(ep["i0"], ep["iR"])]]
        idx = px.index
        s = st_all[st_all["inst"] == signal_of(inst)].copy()
        s["i"] = idx.searchsorted(s["date"].values, side="left")
        s = s[s["i"] < len(idx)]
        for e in ep.itertuples():
            win = s[(s["i"] >= e.i0 - PRE_DAYS) & (s["i"] < e.iR)]
            right, wrong = win[win["dir"] == e.dir], win[win["dir"] == -e.dir]
            row = {"instrument": inst, "t0": e.t0, "tR": e.tR, "direction": "rise" if e.dir > 0 else "fall",
                   "move_pct": e.move_pct, "warned": len(right) > 0, "wrong_way_news": len(wrong) > 0,
                   "lead_days": np.nan, "category": None, "first_title": None, "first_source": None}
            if len(right):
                f = right.sort_values("i").iloc[0]
                row.update(lead_days=int(e.iR - f["i"]), category=f["primary_category"],
                           first_title=f["title"], first_source=f["publication"])
                for cat, g in right.groupby("primary_category"):
                    alarms.append({"instrument": inst, "category": cat, "lead_days": int(e.iR - g["i"].min())})
            moves.append(row)
        # alarms that came true: strong stories followed by a big move their way within MOVE_DAYS
        strong = s[s["intensity"] >= 2]
        for r in strong.itertuples():
            hit = ep[(ep["dir"] == r.dir) & (ep["i0"] >= r.i - PRE_DAYS) & (ep["iR"] > r.i) &
                     (ep["i0"] <= r.i + MOVE_DAYS)]
            alarms.append({"instrument": inst, "category": r.primary_category, "strong": True, "came_true": len(hit) > 0})
    M = pd.DataFrame(moves)
    A = pd.DataFrame(alarms)
    if M.empty:
        return {"moves": M, "by_category": pd.DataFrame(), "thresholds": thrs}
    # chance that a random day lies in the [t0 - PRE, tR) window of some same-direction move
    n_days = sum(len(P[i].dropna()) for i in thrs)
    win_days = float(((M["tR"] - M["t0"]).dt.days * 5 / 7 + PRE_DAYS).sum()) / 2   # either direction
    chance = min(1.0, win_days / max(n_days, 1))
    lead = A[A.get("lead_days").notna()] if "lead_days" in A else pd.DataFrame()
    strong = A[A.get("strong") == True] if "strong" in A else pd.DataFrame()  # noqa: E712
    cats = sorted(set(lead["category"].dropna()) | set(strong["category"].dropna()))
    rows = []
    for c in cats:
        l = lead[lead["category"] == c]["lead_days"]
        sc = strong[strong["category"] == c]
        rows.append({"category": c, "moves_warned": len(l), "coverage": len(l) / len(M),
                     "median_lead_days": float(l.median()) if len(l) else np.nan,
                     "mean_lead_days": float(l.mean()) if len(l) else np.nan,
                     "strong_stories": len(sc), "came_true": float(sc["came_true"].mean()) if len(sc) else np.nan,
                     "chance": chance})
    by = pd.DataFrame(rows).sort_values("mean_lead_days", ascending=False)
    w = M[M["warned"]]
    return {"moves": M, "by_category": by, "thresholds": thrs, "chance": chance,
            "coverage": float(M["warned"].mean()), "wrong_way_coverage": float(M["wrong_way_news"].mean()),
            "median_lead": float(w["lead_days"].median()) if len(w) else np.nan,
            "share_lead_ge3": float((w["lead_days"] >= 3).mean()) if len(w) else np.nan,
            "came_true": float(strong["came_true"].mean()) if len(strong) else np.nan}


def _held_since(ans: dict, right: int, iR: int, lo: int, hi: int) -> int:
    """Trading days before the recognition day iR since which the answer has been the right option
    without interruption (0 if it was not right on the day before iR). Negative: days after iR
    until it first gives the right option (capped at hi + 1)."""
    k = iR - 1
    if ans.get(k) == right:
        while k - 1 >= lo and ans.get(k - 1) == right:
            k -= 1
        return iR - k
    for j in range(iR, hi + 1):
        if ans.get(j) == right:
            return iR - j
    return iR - (hi + 1)


def agility(rows: pd.DataFrame, px: pd.Series, K: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """rows: replay rows of the 5-day decision (period, answer, price_answer), out of sample.
    Per big move after the cutoff: days ahead of the market with the right option held (news
    model and the same model without news), and the share of right answers by day relative to tR."""
    px = px.dropna()
    ep, _ = episodes(px)
    idx = px.index
    r = rows.copy()
    r["i"] = idx.searchsorted(r["period"].values, side="left")
    an, ap = dict(zip(r["i"], r["answer"])), dict(zip(r["i"], r["price_answer"]))
    out, curve = [], []
    for e in ep.itertuples():
        lo, hi = e.i0 - 2 * PRE_DAYS, e.i1
        if lo < r["i"].min() or hi > r["i"].max():
            continue
        right = K - 1 if e.dir > 0 else 0
        hn, hp = _held_since(an, right, e.iR, lo, hi), _held_since(ap, right, e.iR, lo, hi)
        out.append({"t0": e.t0, "tR": e.tR, "direction": "rise" if e.dir > 0 else "fall", "move_pct": e.move_pct,
                    "news_days_ahead": hn, "no_news_days_ahead": hp, "gain_days": hn - hp})
        for k in range(-10, 6):
            j = e.iR + k
            if j in an:
                curve.append({"day": k, "news": an[j] == right, "no_news": ap[j] == right})
    c = pd.DataFrame(curve)
    if len(c):
        c = c.groupby("day")[["news", "no_news"]].mean().reset_index()
    return pd.DataFrame(out), c


def agility_summary(a: pd.DataFrame, curve: pd.DataFrame | None = None) -> dict:
    if a.empty:
        return {}
    out = {"moves": len(a), "median_gain": float(a["gain_days"].median()), "mean_gain": float(a["gain_days"].mean()),
           "earlier": float((a["gain_days"] > 0).mean()), "same": float((a["gain_days"] == 0).mean()),
           "later": float((a["gain_days"] < 0).mean()),
           "news_ahead": float((a["news_days_ahead"] > 0).mean()),
           "no_news_ahead": float((a["no_news_days_ahead"] > 0).mean()),
           "news_median_ahead": float(a["news_days_ahead"].median()),
           "no_news_median_ahead": float(a["no_news_days_ahead"].median())}
    if curve is not None and len(curve):
        pre = curve[curve["day"] < 0]
        out["right_before_news"] = float(pre["news"].mean())
        out["right_before_no_news"] = float(pre["no_news"].mean())
        c = curve.sort_values("day")
        reach = lambda col: next((int(d) for d, v in zip(c["day"], c[col]) if v >= RELIABLE), 1)  # noqa: E731
        out["reliable_day_news"], out["reliable_day_no_news"] = reach("news"), reach("no_news")
        out["agility_gain"] = out["reliable_day_no_news"] - out["reliable_day_news"]
    return out


def report(ev: pd.DataFrame, prices: pd.DataFrame, instruments: list[str], replays: dict, K: int,
           summary: pd.DataFrame | None = None, covered: pd.Series | None = None) -> dict:
    """Everything step 10 shows. replays: instrument -> replay result of the 5-day decision.
    covered: business days with complete news collection (moves elsewhere are not judged)."""
    ew = early_warning(ev, prices, instruments, covered)
    P = daily_panel(prices)
    ags, curves, per, news_share = [], [], [], []
    for inst, r in replays.items():
        if not r or "error" in r:
            continue
        a, c = agility(r["rows"], P[inst], K)
        if len(a):
            a["instrument"] = inst
            ags.append(a)
            per.append({"instrument": inst, **agility_summary(a, c)})
        if len(c):
            c["instrument"] = inst
            curves.append(c)
        # rows whose explanation has no weight at all (fully regularised) carry no information
        news_share += [g.get("news", np.nan) for g in r["rows"]["groups"] if sum(g.values()) > 0]
    A = pd.concat(ags) if ags else pd.DataFrame()
    C = pd.concat(curves).groupby("day")[["news", "no_news"]].mean().reset_index() if curves else pd.DataFrame()
    out = {"early": ew, "agility": A, "agility_curve": C, "agility_by_instrument": pd.DataFrame(per),
           "agility_summary": agility_summary(A, C) if len(A) else {},
           "news_weight_share": float(np.nanmean(news_share)) if news_share else np.nan,
           "dependence_points": (ew.get("coverage", np.nan) - ew.get("wrong_way_coverage", np.nan)) * 100}
    if summary is not None and len(summary):
        s = summary
        out["skill_gain"] = float((s["bal_acc"] - s["no_news_bal_acc"]).mean())
        out["skill_over_chance_news"] = float((s["bal_acc"] - s["chance"]).mean())
        out["skill_over_chance_no_news"] = float((s["no_news_bal_acc"] - s["chance"]).mean())
        if "q_logloss" in s:   # primary test: compact model vs its no-news twin, log-loss, BH-corrected
            out["clear_gain"] = int(((s["q_logloss"] < 0.05) & (s["logloss_gain"] > 0)).sum())
        else:
            out["clear_gain"] = int(((s["q_model"] < 0.05) & (s["diff_model"] > 0)).sum())
        out["cases"] = len(s)
    return out
