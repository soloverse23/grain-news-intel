"""Orchestration: corpus pipeline (stages 2-6) and knowledge-engine training (E1-E4, models)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import analysis, extract, prices, refine, sources, store
from .config import INSTRUMENT_FOR_COMMODITY, MODEL_DIR, WORKSPACE
from .decisions import load_all
from .indicators import base_frame, panel
from .model import (BASELINES, MODELS, NEWS_RULE, benjamini_hochberg, block_bootstrap_ci, buyer_simulation,
                    calibration_table, features, fit_final, outcome, paired_test, returns,
                    seller_simulation, walk_forward)

ENGINE_FILE = WORKSPACE / "engine_results.joblib"
SIS_FILE = WORKSPACE / "source_scores.joblib"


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
    joblib.dump(res, SIS_FILE)
    return res


def source_weights() -> dict:
    """Weights for signal aggregation: 0.5 + SIS (range 0.5-1.5); unranked sources get 0.5."""
    if not SIS_FILE.exists():
        return {}
    t = joblib.load(SIS_FILE)["table"]
    return {s: 0.5 + (v if pd.notna(v) else 0.0) for s, v in zip(t["source"], t["SIS"])}


def frames(weighted: bool = True, freq: str = "W"):
    clean = store.read("clean", ["id", "date", "publication", "title"])
    d = base_frame(clean, store.read("extraction"), source_weights() if weighted else None,
                   store.read("dedup", ["id", "cluster_size"]), store.read("topics", ["id", "topic"]))
    return d, panel(d, freq, weighted=True)


def train_engine(instruments: list[str] | None = None, weighted: bool = True, tune: bool = True,
                 progress=None) -> dict:
    p = prices.load()
    if p.empty:
        raise RuntimeError("No price data loaded.")
    d, _ = frames(weighted)
    panels = {f: panel(d, f) for f in ("W", "D")}
    rets = {f: returns(p, f) for f in ("W", "D")}
    wret = rets["W"]
    insts = instruments or [i for i in sorted(set(INSTRUMENT_FOR_COMMODITY.values())) if i in wret]
    res = {"instruments": insts, "weighted": weighted, "evidence": {}, "decisions": {}}
    for inst in insts:
        res["evidence"][inst] = {
            "lead_lag": analysis.lead_lag(panels["W"], wret, inst),
            "lead_lag_daily": analysis.lead_lag(panels["D"], rets["D"], inst, max_lag=10),
            "granger": analysis.granger(panels["W"], wret, inst),
            "risk_vol": {k: v for k, v in analysis.risk_volatility(panels["W"], p, inst).items() if k != "frame"},
        }
    path, tests = analysis.event_study(d, p, INSTRUMENT_FOR_COMMODITY)
    res["event_study"] = {"path": path, "tests": tests}
    for dec in load_all():
        for inst in insts:
            if progress:
                progress(f"{dec.name} / {inst}")
            X = features(panels[dec.freq], rets[dec.freq], inst)
            o = outcome(dec, p, inst, X.index)
            P, metrics, hps = walk_forward(dec, X, o, tune)
            if P.empty:
                continue
            news = metrics[metrics["model"].isin(MODELS)]
            best = news.sort_values("balanced_accuracy").iloc[-1]["model"]
            base = metrics[metrics["model"].isin(BASELINES)].sort_values("balanced_accuracy").iloc[-1]["model"]
            fit = fit_final(dec, X, o, inst, best)
            item = {"P": P, "metrics": metrics, "best_model": best, "best_baseline": base,
                    "hyperparameters": hps, "freq": dec.freq,
                    "test_vs_baseline": paired_test(P, best, base, block=4 if dec.freq == "W" else 10),
                    "test_rule_vs_baseline": paired_test(P, NEWS_RULE, base, block=4 if dec.freq == "W" else 10),
                    "ci": block_bootstrap_ci(P, best, block=4 if dec.freq == "W" else 10),
                    "calibration": calibration_table(P, best),
                    "importance": fit["importance"], "meta": fit["meta"]}
            if best == "Gradient boosting":
                item["importance"] = fit_final(dec, X, o, inst, "Logistic regression")["importance"]
                fit_final(dec, X, o, inst, best)
            r = rets[dec.freq][inst]
            if dec.key == "sell_timing":
                item["simulation"] = seller_simulation(P, best, r)
            elif dec.key == "buy_timing":
                item["simulation"] = buyer_simulation(P, best, r)
            res["decisions"][(dec.key, inst)] = item
    # multiple-testing correction across all decision x instrument pairs
    keys = list(res["decisions"])
    for field in ("test_vs_baseline", "test_rule_vs_baseline"):
        q = benjamini_hochberg(pd.Series([res["decisions"][k][field]["p_value"] for k in keys], index=range(len(keys))))
        for i, k in enumerate(keys):
            res["decisions"][k][field]["q_value"] = q[i]
    joblib.dump(res, ENGINE_FILE)
    store.log_run("engine", {"instruments": insts, "decisions": [x.key for x in load_all()], "tuned": tune})
    return res


def load_engine() -> dict | None:
    return joblib.load(ENGINE_FILE) if ENGINE_FILE.exists() else None


def load_sis() -> dict | None:
    return joblib.load(SIS_FILE) if SIS_FILE.exists() else None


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
                     "diff_model": t["diff"], "q_model": t.get("q_value"),
                     "diff_rule": tr["diff"], "q_rule": tr.get("q_value"),
                     "outcome_if_action": b["mean_outcome_action"], "outcome_if_no_action": b["mean_outcome_no_action"]})
    return pd.DataFrame(rows)
