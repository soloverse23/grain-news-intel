"""Stage 4: NLP information extraction.

Primary method: one structured-output LLM call per article that performs NER,
event extraction, multi-label classification and market-impact coding against a
fixed JSON schema. Baseline: a transparent lexicon/regex extractor with the same
output schema (used offline and as a comparison method).
Topic modelling (BERTopic if installed, else NMF on TF-IDF) runs separately.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from . import llm, store
from .config import fold, count_terms, STRONG_CUES, WEAK_CUES
from .config import (DIRECTION_BULL, DIRECTION_BEAR, DIRECTION_LEAD_WORDS, DIRECTION_LEAD_WEIGHT,
                     DIRECTION_THRESHOLD)
from .config import (CHUNK, BEARISH_TERMS, BULLISH_TERMS, CATEGORIES, CATEGORY_TERMS, COMMODITIES,
                     COMMODITY_TERMS, EVENT_TYPES, EXTRACTION_EFFORT, EXTRACTION_MODEL, ORIGINS)

_str_list = {"type": "array", "items": {"type": "string"}}
SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "entities": {
            "type": "object",
            "properties": {
                "countries": _str_list, "commodities": _str_list, "companies": _str_list,
                "ports_and_routes": _str_list, "institutions": _str_list,
                "quantities": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"value": {"type": "string"}, "unit": {"type": "string"},
                                   "refers_to": {"type": "string"}},
                    "required": ["value", "unit", "refers_to"], "additionalProperties": False}},
            },
            "required": ["countries", "commodities", "companies", "ports_and_routes",
                         "institutions", "quantities"],
            "additionalProperties": False,
        },
        "events": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": EVENT_TYPES},
                "description": {"type": "string"},
                "location": {"type": "string"},
                "commodity": {"type": "string", "enum": COMMODITIES},
                "event_date": {"type": "string"},
            },
            "required": ["type", "description", "location", "commodity", "event_date"],
            "additionalProperties": False}},
        "categories": {"type": "array", "items": {"type": "string", "enum": list(CATEGORIES)}},
        "primary_category": {"type": "string", "enum": list(CATEGORIES)},
        "grain_origin": {"type": "string", "enum": ORIGINS},
        "market_impact": {
            "type": "object",
            "properties": {
                "commodity": {"type": "string", "enum": COMMODITIES},
                "direction": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
                "intensity": {"type": "integer", "enum": [0, 1, 2, 3]},
                "rationale": {"type": "string"},
            },
            "required": ["commodity", "direction", "intensity", "rationale"],
            "additionalProperties": False,
        },
        "risk_flag": {"type": "boolean"},
        "opportunity_flag": {"type": "boolean"},
    },
    "required": ["summary", "entities", "events", "categories", "primary_category",
                 "grain_origin", "market_impact", "risk_flag", "opportunity_flag"],
    "additionalProperties": False,
}

SYSTEM = f"""You are an analyst coding news articles for an academic study of market intelligence
in Romania's grain sector. Code only what the article states; do not add outside knowledge.

Categories (multi-label):
{chr(10).join(f'- {k}: {v}' for k, v in CATEGORIES.items())}

grain_origin: distinguish Romanian-origin grain from foreign (mostly Ukrainian) grain moving
through Romanian infrastructure. Use not_applicable if the article is not about physical flows.

market_impact: the expected short-term effect on prices relevant to a Romanian grain trader
(Euronext/MATIF wheat, corn, rapeseed and Black Sea FOB values).
- bullish = upward price pressure (supply loss, export bans elsewhere, logistics disruption,
  strong demand); bearish = downward pressure (larger supply, resumed flows, weak demand).
- intensity: 0 none, 1 minor, 2 material, 3 major market-moving.
Quantities: copy numbers exactly as written (value), with unit and what they refer to.
event_date: ISO date if stated, otherwise empty string."""


def llm_extract(text: str) -> dict:
    return llm.json_call(SYSTEM, f"Article:\n{text}", SCHEMA, EXTRACTION_MODEL,
                         EXTRACTION_EFFORT, 6000)


# ---------------------------------------------------------------- lexicon baseline
_COUNTRIES = ["Romania", "Ukraine", "Russia", "Bulgaria", "Moldova", "Turkey", "Egypt",
              "Poland", "Hungary", "Slovakia", "France", "Germany", "China", "Saudi Arabia",
              "Algeria", "Spain", "Italy", "United States", "EU", "European Union"]
_PORTS = ["Constanta", "Constanța", "Galati", "Galați", "Braila", "Brăila", "Sulina",
          "Izmail", "Reni", "Odesa", "Odessa", "Chornomorsk", "Bosphorus", "Danube",
          "Black Sea Grain Initiative", "Solidarity Lanes", "Sulina channel"]
_INSTIT = ["European Commission", "Ministry of Agriculture", "USDA", "FAO", "IGC",
           "World Bank", "UN", "NATO", "Romanian government", "Strategie Grains", "Coceral"]
_COMPANIES = ["Cargill", "ADM", "Bunge", "Louis Dreyfus", "LDC", "COFCO", "Viterra",
              "Comvex", "Chimpex", "Agricover", "Ameropa", "Glencore", "Kernel", "Nibulon"]
_QTY = re.compile(r"(\d[\d,.]*)\s*(million|mln|thousand|bn|billion)?\s*(tonnes|tons|t\b|hectares|ha\b|%|percent|euros?|\$|dollars|vessels|ships)",
                  re.I)
_EVENT_RULES = [
    ("export_restriction", r"export (ban|restriction|quota|licen)|ban(s|ned)? (on )?exports"),
    ("import_restriction", r"import (ban|restriction|licen)|ban(s|ned)? (on )?imports"),
    ("production_disruption", r"crop (damage|loss|failure)|lower (output|harvest)"),
    ("crop_forecast_change", r"(forecast|estimate)s? (cut|raised|lowered|revised)|(cut|raise[sd]?) (its )?(crop|harvest) (forecast|estimate)"),
    ("weather_event", r"drought|frost|heatwave|flood|dry weather|rainfall"),
    ("logistics_disruption", r"(congestion|backlog|queue|halt(ed)?|suspend(ed)?|closure|low water)"),
    ("port_or_corridor_change", r"(corridor|grain initiative|shipping lane|new route|transit)"),
    ("infrastructure_investment", r"(invest|expansion|new terminal|upgrade|capacity)"),
    ("policy_change", r"(regulation|decree|law|measure|tariff|duty|subsid)"),
    ("demand_change", r"(tender|demand|purchase[sd]?|bought|buyers)"),
    ("military_or_security_incident", r"(drone|missile|attack|strike|mine)"),
    ("price_report", r"(prices? (rose|fell|jumped|dropped|climbed)|futures)"),
]


def _find(text: str, names: list[str]) -> list[str]:
    return sorted({n for n in names if re.search(r"\b" + re.escape(n) + r"\b", text)})


def lexicon_direction(text: str, title: str = "") -> tuple[str, float, int, int]:
    """Direction lexicon v2: supply-logic phrases, title + lead weighted, long texts damped.
    net = (bull - bear in full text) * min(1, 500/words) + w * (bull - bear in title + lead)."""
    low = fold(text); words = low.split()
    lead = fold(title) + " " + " ".join(words[:DIRECTION_LEAD_WORDS])
    bull, bear = count_terms(low, DIRECTION_BULL), count_terms(low, DIRECTION_BEAR)
    k = min(1.0, 500 / max(len(words), 1))
    net = (bull - bear) * k + DIRECTION_LEAD_WEIGHT * (count_terms(lead, DIRECTION_BULL)
                                                      - count_terms(lead, DIRECTION_BEAR))
    d = "bullish" if net >= DIRECTION_THRESHOLD else ("bearish" if net <= -DIRECTION_THRESHOLD else "neutral")
    return d, float(net), bull, bear


def lexicon_extract(text: str, title: str = "") -> dict:
    low = fold(text)
    comm_hits = {c: count_terms(low, ts) for c, ts in COMMODITY_TERMS.items()}
    commodities = [c for c, n in comm_hits.items() if n]
    main_comm = max(comm_hits, key=comm_hits.get) if commodities else "general"
    cat_scores = {c: count_terms(low, ts) for c, ts in CATEGORY_TERMS.items()}
    cats = [c for c, s in cat_scores.items() if s >= 2] or [max(cat_scores, key=cat_scores.get)]
    primary = max(cats, key=lambda c: cat_scores[c])
    events = []
    for et, pat in _EVENT_RULES:
        m = re.search(pat, low)
        if m:
            s = max(0, m.start() - 80)
            events.append({"type": et, "description": text[s:m.end() + 80].replace("\n", " ").strip(),
                           "location": "", "commodity": main_comm, "event_date": ""})
    direction, net, bull, bear = lexicon_direction(text, title)
    if direction == "neutral":
        net = 0
    # Strength comes from magnitude cues in the text, not from how many direction words it has.
    strong, weak = count_terms(low, STRONG_CUES), count_terms(low, WEAK_CUES)
    intensity = 0 if net == 0 else (1 if weak > strong else 3 if strong >= 2 else 2 if strong == 1 else 1)
    ro = any(w in low for w in ("romanian wheat", "romanian corn", "romania's harvest", "romanian farmers", "romanian crop", "romania exported"))
    ua = "ukrainian" in low and any(w in low for w in ("transit", "through romania", "constanta", "danube"))
    origin = "both" if ro and ua else "romanian" if ro else "ukrainian_transit" if ua else "not_applicable"
    qty = [{"value": m.group(1) + (" " + m.group(2) if m.group(2) else ""), "unit": m.group(3),
            "refers_to": ""} for m in _QTY.finditer(text)][:15]
    first = re.split(r"(?<=[.!?])\s", text.replace("\n", " "))
    return {
        "summary": first[0][:300] if first else "",
        "entities": {"countries": _find(text, _COUNTRIES), "commodities": commodities,
                     "companies": _find(text, _COMPANIES), "ports_and_routes": _find(text, _PORTS),
                     "institutions": _find(text, _INSTIT), "quantities": qty},
        "events": events[:6], "categories": cats, "primary_category": primary,
        "grain_origin": origin,
        "market_impact": {"commodity": main_comm, "direction": direction, "intensity": intensity,
                          "rationale": f"direction v2: net={net:.2f}, bullish phrases={bull}, bearish phrases={bear}"},
        "risk_flag": bool(direction == "bullish" and any(e["type"] in ("logistics_disruption", "military_or_security_incident", "export_restriction", "weather_event") for e in events)),
        "opportunity_flag": "opportunity" in cats,
    }


# ---------------------------------------------------------------- run + flatten
def specificity(e: dict) -> float:
    """Informational specificity of one article in [0,1]:
    1 - exp(-(entities + 2*quantities + 2*events) / 12)."""
    ent = e.get("entities", {})
    n_ent = sum(len(ent.get(k, [])) for k in ("countries", "commodities", "companies",
                                               "ports_and_routes", "institutions"))
    n_q, n_ev = len(ent.get("quantities", [])), len(e.get("events", []))
    return float(1 - np.exp(-(n_ent + 2 * n_q + 2 * n_ev) / 12))


def flatten(ids, results, method) -> pd.DataFrame:
    rows = []
    for i, r in zip(ids, results):
        mi = r.get("market_impact", {})
        d = {"bullish": 1, "bearish": -1}.get(mi.get("direction"), 0)
        rows.append({
            "id": i, "method": method, "json": json.dumps(r),
            "summary": r.get("summary", ""),
            "categories": ";".join(r.get("categories", [])),
            "primary_category": r.get("primary_category", ""),
            "event_types": ";".join(sorted({e["type"] for e in r.get("events", [])})),
            "n_events": len(r.get("events", [])),
            "n_entities": sum(len(r.get("entities", {}).get(k, [])) for k in
                              ("countries", "commodities", "companies", "ports_and_routes", "institutions")),
            "n_quantities": len(r.get("entities", {}).get("quantities", [])),
            "grain_origin": r.get("grain_origin", ""),
            "impact_commodity": mi.get("commodity", "general"),
            "direction": mi.get("direction", "neutral"), "intensity": int(mi.get("intensity", 0)),
            "signal": d * int(mi.get("intensity", 0)),
            "risk_flag": bool(r.get("risk_flag")), "opportunity_flag": bool(r.get("opportunity_flag")),
            "specificity": round(specificity(r), 4),
            "error": r.get("_error", ""),
        })
    return pd.DataFrame(rows)


EXTRACT_OUT_TOKENS = 900


def _user(text: str) -> str:
    return f"Article:\n{text}"


def plan_extraction(relevant_ids: set) -> dict:
    todo = [i for i in relevant_ids if i not in set(store.read("extraction", ["id"]).get("id", []))]
    if not todo:
        return {"requests": 0}
    sample = store.query("SELECT text FROM clean WHERE id IN (SELECT unnest(?)) USING SAMPLE 200 ROWS", [todo])
    est = llm.estimate_cost(SYSTEM, sample["text"].map(_user).tolist(), EXTRACTION_MODEL, EXTRACT_OUT_TOKENS)
    f = len(todo) / max(1, len(sample))
    return {**est, "requests": len(todo), "usd_standard": round(est["usd_standard"] * f, 2),
            "usd_batch": round(est["usd_batch"] * f, 2)}


def run_extraction(relevant_ids: set, method: str = "auto", progress=None) -> pd.DataFrame:
    """Incremental: extracts only relevant articles without an extraction; rows of articles
    that are no longer relevant are removed."""
    cur = store.read("extraction")
    use_llm = (method == "llm") or (method == "auto" and llm.available())
    m = "llm:" + EXTRACTION_MODEL if use_llm else "lexicon"
    if not cur.empty:
        cur = cur[cur["id"].isin(relevant_ids) & (cur["method"] == m)]
    done = set(cur["id"]) if not cur.empty else set()
    todo = sorted(relevant_ids - done)
    parts = [cur] if not cur.empty else []
    for s in range(0, len(todo), CHUNK):
        ids = todo[s:s + CHUNK]
        d = store.query("SELECT c.id, c.text, coalesce(a.title, '') AS title FROM clean c "
                        "LEFT JOIN articles a USING (id) WHERE c.id IN (SELECT unnest(?))", [ids])
        if use_llm:
            res = llm.run_many(SYSTEM, d["text"].map(_user).tolist(), SCHEMA, EXTRACTION_MODEL,
                               EXTRACTION_EFFORT, 6000, progress)
            res = [r if "_error" not in r else {**lexicon_extract(t, ti), "_error": r["_error"]}
                   for r, t, ti in zip(res, d["text"], d["title"])]
        else:
            res = [lexicon_extract(t, ti) for t, ti in zip(d["text"], d["title"])]
        parts.append(flatten(d["id"].tolist(), res, m))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    store.write(out, "extraction")
    store.set_funnel("extracted", len(out), m)
    return out


# ---------------------------------------------------------------- topics
def run_topics(ids: set, n_topics: int = 12, fit_sample: int = 30000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Topics are fitted on a random sample (at most `fit_sample` articles) and applied to all."""
    from .refine import lemma_tokens
    d = store.query("SELECT id, date, text FROM clean WHERE id IN (SELECT unnest(?))", [sorted(ids)])
    d["lemmas"] = d["text"].map(lemma_tokens)
    try:
        from bertopic import BERTopic  # optional heavy dependency
        tm = BERTopic(min_topic_size=max(5, len(d) // 80))
        topics, _ = tm.fit_transform(d["text"].tolist())
        info = tm.get_topic_info()
        labels = {r.Topic: r.Name for r in info.itertuples()}
        assign = pd.DataFrame({"id": d["id"], "topic": topics, "topic_label": [labels[t] for t in topics]})
        method = "BERTopic"
    except ImportError:
        from sklearn.decomposition import NMF
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(max_df=0.6, min_df=3, ngram_range=(1, 2), max_features=100000)
        fit = d.sample(min(len(d), fit_sample), random_state=0)
        Xf = vec.fit_transform(fit["lemmas"])
        k = int(min(n_topics, max(2, Xf.shape[0] // 10)))
        nmf = NMF(n_components=k, init="nndsvd", random_state=0, max_iter=400).fit(Xf)
        W = nmf.transform(vec.transform(d["lemmas"]))
        terms = np.array(vec.get_feature_names_out())
        labels = {t: ", ".join(terms[np.argsort(nmf.components_[t])[::-1][:6]]) for t in range(k)}
        top = W.argmax(1)
        assign = pd.DataFrame({"id": d["id"], "topic": top, "topic_label": [labels[t] for t in top],
                               "weight": W.max(1).round(4)})
        method = "NMF (TF-IDF)"
    assign["method"] = method
    assign = assign.merge(d[["id", "date"]], on="id")
    assign["topic"] = assign["topic"].astype(int)
    store.write(assign, "topics")
    summary = (assign.groupby(["topic", "topic_label"]).size().rename("articles")
               .reset_index().sort_values("articles", ascending=False))
    return assign, summary
