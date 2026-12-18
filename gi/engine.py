"""Orchestration: corpus pipeline (stages 2-6) and knowledge-engine training (E1-E4, models)."""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd

from . import analysis, extract, prices, refine, sources, store
from . import signal as newsig
from .config import INSTRUMENT_FOR_COMMODITY, SIGNAL_OF, ds_dir, signal_of
from .decisions import load_all
from .indicators import base_frame, panel
from .model import (BASELINES, MODELS, NEWS_ONLY, NEWS_RULE, PRICE_CORE, PRICE_SEASON, benjamini_hochberg,
                    paired_logloss_test, block_bootstrap_ci, 
                    calibration_table, features, fit_final, outcome, paired_test, returns,
                    seller_simulation, walk_forward)

def engine_file():
    return ds_dir() / "engine_results.joblib"


def sis_file():
    return ds_dir() / "source_scores.joblib"


def run_corpus(method: str = "auto", dedup_threshold: float = 0.8, progress=None) -> dict:
    """Stages 2-5. Preprocessing and extraction are incremental; deduplication and relevance
    are recomputed over the whole corpus (LLM answers come from the cache)."""
    refine.preprocess(progress)
    refine.deduplicate(dedup_threshold, progress=progress)
    rel = refine.screen_relevance(method, progress)
    ids = refine.final_relevant_ids(rel)
    extract.run_extraction(ids, method, progress)
    extract.run_topics(ids)
    store.log_run("corpus", {"method": method, "articles": store.count("articles"), "relevant": len(ids)})
    return score_sources()


def continue_after_review(method: str = "auto", progress=None) -> dict:
    ids = refine.final_relevant_ids(store.read("relevance"))
    extract.run_extraction(ids, method, progress)
    extract.run_topics(ids)
    return score_sources()


def reset_corpus(keep_prices: bool = True) -> None:
    """Start a new corpus (e.g. when switching from the demo to crawled data). Crawl state
    (frontier, fetched pages) is kept; it can be re-promoted at any time."""
    for t in ["articles", "ingested_files", "funnel", "relabels"] + store.STAGE_CHAIN:
        store.drop(t)
    if not keep_prices:
        store.drop("prices")
    for f in (engine_file(), sis_file()):
        if f.exists():
            f.unlink()


def score_sources(weights: dict | None = None, use_extended: bool = False, min_relevant: int = 5) -> dict:
    clean = store.read("clean", ["id", "publication", "date", "agency"])
    dd, rel, ex = store.read("dedup"), store.read("relevance"), store.read("extraction")
    ids = refine.final_relevant_ids(rel)
    p = prices.load()
    fwd = prices.forward_returns(p) if not p.empty else None
    a = sources.article_frame(clean, dd, ids, ex, fwd)
    df = sources.compute_sis(a, weights, min_relevant=min_relevant, use_extended=use_extended)
    sens, sstats = sources.sensitivity(df)
    df["explanation"] = [sources.explain(r, df) for _, r in df.iterrows()]
    res = {"table": df, "criteria": df.attrs["criteria"], "weights": df.attrs["weights"],
           "sensitivity": sens, "sensitivity_stats": sstats}
    joblib.dump(res, sis_file())
    return res


def source_weights() -> dict:
    """Weights for signal aggregation: 0.5 + SIS (range 0.5-1.5); unranked sources get 0.5."""
    if not sis_file().exists():
        return {}
    t = joblib.load(sis_file())["table"]
    return {s: 0.5 + (v if pd.notna(v) else 0.0) for s, v in zip(t["source"], t["SIS"])}


def frames(weighted: bool = True, freq: str = "W"):
    clean = store.read("clean", ["id", "date", "publication", "title"])
    d = base_frame(clean, store.read("extraction"), source_weights() if weighted else None,
                   store.read("dedup", ["id", "cluster_size"]), store.read("topics", ["id", "topic"]))
    return d, panel(d, freq, weighted=True)


def _gdelt_panel(freq: str) -> pd.DataFrame:
    """Daily GDELT volume and tone per discovery query, aggregated to the panel frequency."""
    g = store.read("gdelt_daily")
    if g.empty:
        return pd.DataFrame()
    g["date"] = pd.to_datetime(g["date"])
    t = g["date"].dt.to_period("W-FRI").dt.end_time.dt.normalize() if freq == "W" else \
        g["date"].map(pd.offsets.BDay().rollforward).dt.normalize()
    g["t"] = t
    vol = g.pivot_table(index="t", columns="query", values="volume", aggfunc="sum")
    tone = g.pivot_table(index="t", columns="query", values="tone", aggfunc="mean")
    vol.columns = [f"GDELT_vol_{c}" for c in vol.columns]
    tone.columns = [f"GDELT_tone_{c}" for c in tone.columns]
    return pd.concat([np.log1p(vol), tone], axis=1)


COVERAGE_MIN = 0.8   # a period counts as collected when >= 80% of its expected news volume is discovered


def coverage_mask(index: pd.DatetimeIndex, freq: str) -> pd.Series | None:
    """True for periods whose news collection is essentially complete. With an automated crawl,
    every discovery slice has an expected article count (from the news index's volume timeline);
    it is spread evenly over the days the slice spans. A period is complete when the slices
    already done hold at least COVERAGE_MIN of its expected volume. Days that no slice covers have
    not been planned and count as not collected. None when the corpus was not crawled.
    GI_COVERAGE=panel: the corpus was restricted to the fixed site panel (sitecrawl.restrict_to_panel),
    which the site crawlers cover uniformly over the whole window, so every period counts."""
    if os.environ.get("GI_COVERAGE", "gdelt") == "panel":
        from . import sitecrawl
        if not sitecrawl.panel_ready():
            raise RuntimeError("GI_COVERAGE=panel but site discovery has not finished for every panel site")
        return None
    if not store.count("crawl_slices"):
        return None
    sl = store.read("crawl_slices", ["start", "end", "expected", "done"])
    a, b = pd.to_datetime(sl["start"]), pd.to_datetime(sl["end"])
    days = pd.date_range(min(a.min(), index.min()).normalize(), max(b.max(), index.max()).normalize(), freq="D")
    tot, got = np.zeros(len(days)), np.zeros(len(days))
    for s0, s1, e, done in zip(a, b, pd.to_numeric(sl["expected"]).fillna(0), sl["done"]):
        i, j = days.searchsorted(s0.normalize()), days.searchsorted(s1.normalize(), side="right")
        j = max(j, i + 1)
        per_day = max(float(e), 1.0) / (j - i)
        tot[i:j] += per_day
        if bool(done):
            got[i:j] += per_day
    per = days.to_period("W-FRI").end_time.normalize() if freq == "W" else \
        pd.DatetimeIndex(days.map(pd.offsets.BDay().rollforward)).normalize()
    g = pd.DataFrame({"tot": tot, "got": got}, index=days).groupby(per).sum()
    share = (g["got"] / g["tot"].replace(0, np.nan)).fillna(0)
    return (share >= COVERAGE_MIN).reindex(index).fillna(False).astype(bool)


def _masked(pn: pd.DataFrame, freq: str) -> pd.DataFrame:
    m = coverage_mask(pn.index, freq)
    if m is None:
        return pn
    out = pn.astype(float)
    out.loc[~m.values] = np.nan
    out.attrs["covered_share"] = float(m.mean())
    return out


def panels(weighted: bool = True) -> tuple[pd.DataFrame, dict]:
    d, _ = frames(weighted)
    ev = newsig.story_events(d, None) if len(d) else None
    out = {}
    for f in ("W", "D"):
        pn = panel(d, f)
        if ev is not None:
            sp = newsig.story_panel(ev, f)
            pn = pn.join(sp, how="left")
            pn[sp.columns] = pn[sp.columns].fillna(0)
        g = _gdelt_panel(f)
        if len(g):
            pn = pn.join(g, how="left")
            pn[g.columns] = pn[g.columns].ffill().fillna(0)
        out[f] = _masked(pn, f)
    return d, out


class WeightedSignal:
    """News signal with time-aware source weights: for a cutoff, source track records are
    computed from article outcomes known before it (gi.signal), articles are merged into
    stories with those weights, and the instrument's MSI is read from the resulting panel."""

    def __init__(self, d: pd.DataFrame, p: pd.DataFrame):
        self.d, self.outcomes, self._cache = d, newsig.article_outcomes(d, p), {}

    def panel(self, freq: str, cutoff=None) -> pd.DataFrame:
        key = (freq, None if cutoff is None else pd.Timestamp(cutoff))
        if key not in self._cache:
            w, pw = newsig.weights_at(self.outcomes, cutoff)
            self._cache[key] = _masked(panel(newsig.story_frame(self.d, w, pw), freq), freq)
        return self._cache[key]

    def msi(self, freq: str, inst: str, cutoff=None) -> pd.Series:
        pn = self.panel(freq, cutoff)
        return pn.get(f"MSI_{signal_of(inst)}", pd.Series(0.0, index=pn.index))

    def track_record(self, cutoff=None) -> pd.DataFrame:
        return newsig.track_record(self.outcomes, cutoff)


def _load_or_new(weighted: bool) -> dict:
    res = load_engine() or {}
    res.setdefault("evidence", {})
    res.setdefault("decisions", {})
    res["weighted"] = weighted
    return res


def compute_evidence(instruments: list[str] | None = None, weighted: bool = True) -> dict:
    p = prices.load()
    if p.empty:
        raise RuntimeError("No price data loaded.")
    d, pns = panels(weighted)
    rets = {f: returns(p, f) for f in ("W", "D")}
    wret = rets["W"]
    insts = instruments or analysed_instruments(p)
    nf = prices.native_freq(p)
    res = _load_or_new(weighted)
    res["instruments"] = insts
    res["native_freq"] = nf
    res["price_info"] = prices.info(p)
    res["evidence"] = {}
    for inst in insts:
        res["evidence"][inst] = {
            "lead_lag": analysis.lead_lag(pns["W"], wret, inst),
            "lead_lag_daily": analysis.lead_lag(pns["D"], rets["D"], inst, max_lag=10)
            if nf.get(inst) == "D" else pd.DataFrame(),
            "granger": analysis.granger(pns["W"], wret, inst),
            "risk_vol": {k: v for k, v in analysis.risk_volatility(pns["W"], p, inst).items() if k != "frame"},
            "heatmap": analysis.lead_corr_matrix(pns["W"], wret, inst),
        }
    path, tests = analysis.event_study(d, p, event_instruments(p))
    res["event_study"] = {"path": path, "tests": tests}
    joblib.dump(res, engine_file())
    return res


def analysed_instruments(p: pd.DataFrame) -> list[str]:
    """Primary instruments (Romanian prices) first, then traded instruments that reuse their news."""
    have = set(p["instrument"].unique())
    prim = [i for i in dict.fromkeys(INSTRUMENT_FOR_COMMODITY.values()) if i in have]
    return prim + [i for i in SIGNAL_OF if i in have and SIGNAL_OF[i] in prim]


def daily_instruments(p: pd.DataFrame, insts: list[str]) -> list[str]:
    nf = prices.native_freq(p)
    return [i for i in insts if nf.get(i) == "D"]


def event_instruments(p: pd.DataFrame) -> dict:
    """Commodity -> daily-traded instrument for daily event studies: the primary instrument when it
    trades daily, otherwise the daily instrument that carries its signal."""
    nf, out = prices.native_freq(p), {}
    for comm, prim in INSTRUMENT_FOR_COMMODITY.items():
        if nf.get(prim) == "D":
            out[comm] = prim
        else:
            alt = [k for k, v in SIGNAL_OF.items() if v == prim and nf.get(k) == "D"]
            if alt:
                out[comm] = alt[0]
    return out


def train_decisions(tune: bool = True, weighted: bool = True, progress=None) -> dict:
    p = prices.load()
    res = _load_or_new(weighted)
    if not res.get("instruments"):
        res = compute_evidence(weighted=weighted)
    insts = res["instruments"]
    d, pns = panels(weighted=False)          # equal-weight news panel; learned weights enter via ws
    ws = WeightedSignal(d, p)
    rets = {f: returns(p, f) for f in ("W", "D")}
    res["decisions"] = {}
    res["track_record"] = ws.track_record()
    decs = load_all()
    nf = prices.native_freq(p)
    for j, dec in enumerate(decs):
        for inst in insts:
            if dec.freq == "D" and nf.get(inst) != "D":
                continue      # daily questions need a daily-traded price
            if progress:
                progress(f"{dec.name} / {inst}", (j + insts.index(inst) / len(insts)) / len(decs))
            X = features(pns[dec.freq], rets[dec.freq], inst)
            o = outcome(dec, p, inst, X.index)
            P, metrics, hps = walk_forward(dec, X, o, tune,
                                           msi_w_at=lambda c, f=dec.freq, i=inst: ws.msi(f, i, c))
            if P.empty:
                continue
            news = metrics[metrics["model"].isin(MODELS)]
            best = news.sort_values("balanced_accuracy").iloc[-1]["model"]
            base = metrics[metrics["model"].isin(BASELINES)].sort_values("balanced_accuracy").iloc[-1]["model"]
            blk = 4 if dec.freq == "W" else 10
            item = {"P": P, "metrics": metrics, "best_model": best, "best_baseline": base,
                    "hyperparameters": hps, "freq": dec.freq,
                    "test_vs_baseline": paired_test(P, best, base, block=blk),
                    "test_rule_vs_baseline": paired_test(P, NEWS_RULE, base, block=blk),
                    # primary: pre-specified compact model vs its exact no-news twin, log-loss
                    "test_news_logloss": paired_logloss_test(P, "Logistic regression", PRICE_CORE, block=blk),
                    "ci": block_bootstrap_ci(P, best, block=blk),
                    "calibration": calibration_table(P, best)}
            Xf = X.copy()
            Xf["news_msi_w"] = ws.msi(dec.freq, inst).reindex(X.index).fillna(0)
            if best == "Gradient boosting":
                item["importance"] = fit_final(dec, Xf, o, inst, "Logistic regression")["importance"]
            fit = fit_final(dec, Xf, o, inst, best)
            item["importance"] = item.get("importance", fit["importance"])
            item["meta"] = fit["meta"]
            r = rets[dec.freq][inst]
            if dec.key in ("week_trade", "month_sales"):
                item["simulation"] = seller_simulation(P, best, r)
            res["decisions"][(dec.key, inst)] = item
    keys = list(res["decisions"])
    for field in ("test_vs_baseline", "test_rule_vs_baseline", "test_news_logloss"):
        q = benjamini_hochberg(pd.Series([res["decisions"][k][field]["p_value"] for k in keys], index=range(len(keys))))
        for i, k in enumerate(keys):
            res["decisions"][k][field]["q_value"] = q[i]
    joblib.dump(res, engine_file())
    store.log_run("engine", {"instruments": insts, "decisions": [x.key for x in decs], "tuned": tune})
    return res


def train_engine(instruments: list[str] | None = None, weighted: bool = True, tune: bool = True,
                 progress=None) -> dict:
    compute_evidence(instruments, weighted)
    return train_decisions(tune, weighted, progress=(lambda m, f: progress(m)) if progress else None)


def load_engine() -> dict | None:
    return joblib.load(engine_file()) if engine_file().exists() else None


def load_sis() -> dict | None:
    return joblib.load(sis_file()) if sis_file().exists() else None


def summary_table(res: dict) -> pd.DataFrame:
    """One row per decision x instrument (all out-of-sample)."""
    names = {x.key: x.name for x in load_all()}
    rows = []
    for (k, inst), it in res["decisions"].items():
        m = it["metrics"].set_index("model")
        b, t, tr = m.loc[it["best_model"]], it["test_vs_baseline"], it["test_rule_vs_baseline"]
        tl = it.get("test_news_logloss", {})
        g = lambda name: m.loc[name, "balanced_accuracy"] if name in m.index else np.nan  # noqa: E731
        rows.append({"decision": names.get(k, k), "key": k, "instrument": inst, "freq": it.get("freq", "W"),
                     "options": int(b["options"]), "chance": b["chance"],
                     "n": int(b["n"]), "news_model": it["best_model"], "bal_acc": b["balanced_accuracy"],
                     "auc": b["auc"], "news_rule_bal_acc": g(NEWS_RULE),
                     "best_no_news": it["best_baseline"], "no_news_bal_acc": g(it["best_baseline"]),
                     "news_only_bal_acc": g(NEWS_ONLY), "price_season_bal_acc": g(PRICE_SEASON),
                     "price_core_bal_acc": g(PRICE_CORE),
                     "logloss_gain": tl.get("diff"), "q_logloss": tl.get("q_value"),
                     "confident_share": b["confident_share"], "confident_accuracy": b["confident_accuracy"],
                     "bal_acc_95ci": it["ci"].get("bal_acc_ci", (np.nan, np.nan)),
                     "diff_model": t["diff"], "q_model": t.get("q_value"),
                     "diff_rule": tr["diff"], "q_rule": tr.get("q_value")})
    return pd.DataFrame(rows)
