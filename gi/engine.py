"""Orchestration: corpus pipeline (stages 2-6) and knowledge-engine training (E1-E4, models)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import analysis, extract, prices, refine, sources, store
from . import signal as newsig
from .config import INSTRUMENT_FOR_COMMODITY, ds_dir
from .decisions import load_all
from .indicators import base_frame, panel
from .model import (BASELINES, MODELS, NEWS_ONLY, NEWS_RULE, PRICE_SEASON, benjamini_hochberg, block_bootstrap_ci, buyer_simulation,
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


def panels(weighted: bool = True) -> tuple[pd.DataFrame, dict]:
    d, _ = frames(weighted)
    out = {}
    for f in ("W", "D"):
        pn = panel(d, f)
        g = _gdelt_panel(f)
        if len(g):
            pn = pn.join(g, how="left")
            pn[g.columns] = pn[g.columns].ffill().fillna(0)
        out[f] = pn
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
            self._cache[key] = panel(newsig.story_frame(self.d, w, pw), freq)
        return self._cache[key]

    def msi(self, freq: str, inst: str, cutoff=None) -> pd.Series:
        pn = self.panel(freq, cutoff)
        return pn.get(f"MSI_{inst}", pd.Series(0.0, index=pn.index))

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
    insts = instruments or [i for i in sorted(set(INSTRUMENT_FOR_COMMODITY.values())) if i in wret]
    res = _load_or_new(weighted)
    res["instruments"] = insts
    for inst in insts:
        res["evidence"][inst] = {
            "lead_lag": analysis.lead_lag(pns["W"], wret, inst),
            "lead_lag_daily": analysis.lead_lag(pns["D"], rets["D"], inst, max_lag=10),
            "granger": analysis.granger(pns["W"], wret, inst),
            "risk_vol": {k: v for k, v in analysis.risk_volatility(pns["W"], p, inst).items() if k != "frame"},
            "heatmap": analysis.lead_corr_matrix(pns["W"], wret, inst),
        }
    path, tests = analysis.event_study(d, p, INSTRUMENT_FOR_COMMODITY)
    res["event_study"] = {"path": path, "tests": tests}
    joblib.dump(res, engine_file())
    return res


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
    for j, dec in enumerate(decs):
        for inst in insts:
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
            if dec.key in ("sell_timing", "sell_week"):
                item["simulation"] = seller_simulation(P, best, r)
            elif dec.key in ("buy_week", "buy_timing"):
                item["simulation"] = buyer_simulation(P, best, r)
            res["decisions"][(dec.key, inst)] = item
    keys = list(res["decisions"])
    for field in ("test_vs_baseline", "test_rule_vs_baseline"):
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
        rows.append({"decision": names.get(k, k), "instrument": inst, "freq": it.get("freq", "W"),
                     "n": int(b["n"]), "news_model": it["best_model"], "bal_acc": b["balanced_accuracy"],
                     "auc": b["auc"], "news_rule_bal_acc": m.loc[NEWS_RULE, "balanced_accuracy"],
                     "best_no_news": it["best_baseline"], "no_news_bal_acc": m.loc[it["best_baseline"], "balanced_accuracy"],
                     "bal_acc_95ci": it["ci"].get("bal_acc_ci", (np.nan, np.nan)),
                     "news_only_bal_acc": m.loc[NEWS_ONLY, "balanced_accuracy"] if NEWS_ONLY in m.index else np.nan,
                     "price_season_bal_acc": m.loc[PRICE_SEASON, "balanced_accuracy"] if PRICE_SEASON in m.index else np.nan,
                     "confident_share": b["confident_share"], "confident_accuracy": b["confident_accuracy"],
                     "diff_model": t["diff"], "q_model": t.get("q_value"),
                     "diff_rule": tr["diff"], "q_rule": tr.get("q_value"),
                     "outcome_if_action": b["mean_outcome_action"], "outcome_if_no_action": b["mean_outcome_no_action"]})
    return pd.DataFrame(rows)
