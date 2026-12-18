"""Stage 8: apply the trained knowledge engine to a new batch of articles.

The batch passes through the same cleaning, relevance screening and extraction as the
historical corpus without being written into it. Its signals are added to the most
recent period (week for weekly decisions, business day for daily ones), each trained decision model returns a probability, and the confidence of
that probability is taken from the model's own out-of-sample record.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import extract, llm, refine
from .config import DECISION_MATRIX, INSTRUMENT_FOR_COMMODITY
from .decisions import load_all
from .indicators import panel
from .model import confidence, features, load_model, returns


def process_batch(raw: pd.DataFrame, method: str = "auto") -> pd.DataFrame:
    d = raw.copy()
    d["title"] = d["title"].map(refine.clean_text)
    d["body"] = d["body"].map(refine.clean_text)
    d["publication"] = d["publication"].map(refine.norm_pub)
    d["date"] = pd.to_datetime(d["date"], errors="coerce").fillna(pd.Timestamp.today().normalize())
    d["date"] = d["date"].dt.date.astype(str)
    d["text"] = d["title"] + "\n\n" + d["body"]
    d = d.drop_duplicates("text")
    if (method == "llm") or (method == "auto" and llm.available()):
        rel = llm.map_parallel(lambda t: llm.json_call(
            refine.REL_SYSTEM, f"Article:\n{t[:12000]}", refine.REL_SCHEMA, refine.RELEVANCE_MODEL,
            refine.RELEVANCE_EFFORT, 800), d["text"].tolist())
        rel = [r if "_error" not in r else refine.lexicon_relevance(t) for r, t in zip(rel, d["text"])]
        ex = llm.map_parallel(extract.llm_extract, d["text"].tolist())
        ex = [e if "_error" not in e else extract.lexicon_extract(t, ti) for e, t, ti in zip(ex, d["text"], d["title"])]
        m = "llm"
    else:
        rel = [refine.lexicon_relevance(t) for t in d["text"]]
        ex = [extract.lexicon_extract(t, ti) for t, ti in zip(d["text"], d["title"])]
        m = "lexicon"
    flat = extract.flatten(d["id"].tolist(), ex, m)
    flat["relevance"] = [r["label"] for r in rel]
    flat["relevance_reason"] = [r["reason"] for r in rel]
    return flat.merge(d[["id", "date", "publication", "title", "url"]], on="id")


def recommend(batch: pd.DataFrame, hist: pd.DataFrame, price_df: pd.DataFrame,
              weights: dict, engine: dict) -> dict:
    """hist: the historical article frame (engine.frames()[0]); price_df: prices.load()."""
    rel = batch[batch["relevance"] == "relevant"].copy()
    default_w = float(np.median(list(weights.values()))) if weights else 1.0
    rel["source_weight"] = rel["publication"].map(weights).fillna(default_w)
    rel["weighted_signal"] = rel["signal"] * rel["source_weight"]
    top = pd.Series(weights).quantile(2 / 3) if weights else np.inf
    rel["top_source"] = rel["publication"].map(weights).fillna(0) >= top
    rel["cluster_size"], rel["topic"] = 1, -1

    new = rel.copy()
    new["date"] = pd.to_datetime(new["date"])
    last = hist["date"].max()
    new.loc[new["date"] <= last, "date"] = last + pd.Timedelta(days=1)
    allf = pd.concat([hist, new[[c for c in hist.columns if c in new.columns]]], ignore_index=True)
    panels, rets = {}, {}
    from .engine import WeightedSignal
    ws = WeightedSignal(allf, price_df)

    rows = []
    for dec in load_all():
        if dec.freq not in panels:
            panels[dec.freq] = panel(allf, dec.freq)
            rets[dec.freq] = returns(price_df, dec.freq)
        pn = panels[dec.freq]
        for inst in engine.get("instruments", []):
            bundle = load_model(dec.key, inst)
            item = engine["decisions"].get((dec.key, inst))
            if bundle is None or item is None:
                continue
            X = features(pn, rets[dec.freq].reindex(pn.index), inst, ws.msi(dec.freq, inst))
            x = X.reindex(columns=bundle["meta"]["features"]).ffill().iloc[[-1]].fillna(0)
            m = bundle["model"]
            pv = np.zeros(dec.K)
            pv[np.asarray(m.classes_, int)] = m.predict_proba(x.values)[0]
            k = int(pv.argmax())
            conf = confidence(item["P"], item["best_model"], pv)
            rows.append({"decision": dec.name, "instrument": inst, "question": dec.question,
                         "probabilities": " · ".join(f"{o} {v:.0%}" for o, v in zip(dec.options, pv)),
                         "recommendation": dec.options[k],
                         "label_definition": dec.describe(),
                         "similar_past_predictions": conf["similar_past_predictions"],
                         "historical_hit_rate": conf["hit_rate"],
                         "base_rate_of_answer": float((item["P"]["y"].values == k).mean()),
                         "hit_rate_95ci": (conf["ci_low"], conf["ci_high"])})
    drivers = []
    rel["abs_w"] = rel["weighted_signal"].abs()
    for _, a in rel[rel["direction"] != "neutral"].sort_values("abs_w", ascending=False).head(10).iterrows():
        area, action = DECISION_MATRIX.get((a["primary_category"], a["direction"]), ("Monitoring", ""))
        drivers.append({"date": str(a["date"])[:10], "source": a["publication"], "title": a["title"],
                        "category": a["primary_category"], "direction": a["direction"],
                        "intensity": int(a["intensity"]),
                        "instrument": INSTRUMENT_FOR_COMMODITY.get(a["impact_commodity"], "WHEAT"),
                        "source_weight": round(float(a["source_weight"]), 2),
                        "contribution": round(float(a["weighted_signal"]), 2),
                        "related_area": area})
    return {"n_batch": len(batch), "n_relevant": len(rel),
            "recommendations": pd.DataFrame(rows), "drivers": pd.DataFrame(drivers)}
