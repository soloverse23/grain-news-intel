"""Stage 7: Validation against human judgement.

1. Annotation workbook (blind: machine labels are not shown to the annotator)
   - sheet 'articles': stratified sample for relevance, categories, direction, origin
   - sheet 'duplicate_pairs': machine-linked pairs and near-miss pairs for duplicate detection
2. Agreement metrics once the workbook is filled in:
   relevance precision/recall/F1, category F1 (per label, micro, macro), direction accuracy and
   Cohen's kappa, origin accuracy, duplicate-detection precision and recall (on the pair sample).
3. Source ranking: Spearman correlation between an expert ranking and the SIS ranking.
"""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, f1_score, precision_recall_fscore_support

from .config import CATEGORIES

CAT_COLS = [f"cat_{c}" for c in CATEGORIES]


def annotation_workbook(clean: pd.DataFrame, dedup: pd.DataFrame, rel: pd.DataFrame,
                        n: int = 150, n_pairs: int = 60, seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    d = rel.merge(clean[["id", "publication", "date", "title", "text"]], on="id")
    # stratify by machine label so that both relevant and non-relevant articles are checked
    parts = []
    for lab, g in d.groupby("label"):
        k = max(1, int(round(n * len(g) / len(d))))
        parts.append(g.sample(min(k, len(g)), random_state=seed))
    s = pd.concat(parts).sample(frac=1, random_state=seed)
    sheet = s[["id", "publication", "date", "title"]].copy()
    sheet["text"] = s["text"].str.slice(0, 3000)
    sheet["relevant_YN"] = ""
    for c in CAT_COLS:
        sheet[c] = ""
    sheet["direction"] = ""   # bullish / bearish / neutral
    sheet["grain_origin"] = ""  # romanian / ukrainian_transit / both / other / not_applicable
    sheet["notes"] = ""

    # duplicate pairs: half machine-linked, half high-similarity pairs the machine did not link
    dd = dedup.merge(clean[["id", "text"]], on="id")
    linked = dd[~dd["is_canonical"]]
    canon = dd[dd["is_canonical"]].set_index("cluster")
    lp = linked.sample(min(n_pairs // 2, len(linked)), random_state=seed)
    pairs = [{"id_a": canon.loc[r.cluster, "id"], "id_b": r.id, "machine_duplicate": 1} for r in lp.itertuples()]
    cs = dd[dd["is_canonical"]].reset_index(drop=True)
    if len(cs) > 10:
        X = TfidfVectorizer(stop_words="english").fit_transform(cs["text"])
        idx = rng.choice(len(cs), min(400, len(cs)), replace=False)
        S = (X[idx] @ X.T).toarray()
        cand = []
        for a, row in zip(idx, S):
            row[a] = 0
            b = int(row.argmax())
            if 0.35 < row[b]:
                cand.append((row[b], a, b))
        for _, a, b in sorted(cand, reverse=True)[: n_pairs // 2]:
            pairs.append({"id_a": cs.at[a, "id"], "id_b": cs.at[b, "id"], "machine_duplicate": 0})
    P = pd.DataFrame(pairs).sample(frac=1, random_state=seed)
    t = clean.set_index("id")["text"].str.slice(0, 1500)
    P["text_a"], P["text_b"] = P["id_a"].map(t), P["id_b"].map(t)
    key = P[["id_a", "id_b", "machine_duplicate"]]
    P = P.drop(columns="machine_duplicate")
    P["same_story_YN"] = ""

    guide = pd.DataFrame({"field": ["relevant_YN", "cat_*", "direction", "grain_origin", "same_story_YN"],
                          "instruction": [
                              "Y if the article contains information relevant to Romania's grain sector, else N",
                              "1 if the category applies (multiple allowed), else leave empty",
                              "Expected short-term price effect: bullish, bearish or neutral",
                              "romanian, ukrainian_transit, both, other or not_applicable",
                              "Y if both texts report the same story (copy or rewrite), else N"]})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        guide.to_excel(w, sheet_name="instructions", index=False)
        sheet.to_excel(w, sheet_name="articles", index=False)
        P.to_excel(w, sheet_name="duplicate_pairs", index=False)
        key.to_excel(w, sheet_name="_pair_key", index=False)  # hidden key used for scoring
        w.book["_pair_key"].sheet_state = "hidden"
    return buf.getvalue()


def _yn(x):
    return str(x).strip().upper()[:1] == "Y"


def evaluate(workbook: bytes, rel: pd.DataFrame, ext: pd.DataFrame) -> dict:
    xl = pd.read_excel(io.BytesIO(workbook), sheet_name=None)
    a = xl["articles"].fillna("")
    a = a[a["relevant_YN"].astype(str).str.strip() != ""]
    out = {"n_annotated": len(a)}
    m = a.merge(rel[["id", "label", "manual_label"]], on="id")
    y_true = m["relevant_YN"].map(_yn).astype(int)
    for policy, pos in {"ambiguous counted as relevant": ("relevant", "ambiguous"),
                        "ambiguous counted as not relevant": ("relevant",)}.items():
        y_pred = m["label"].isin(pos).astype(int)
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        out.setdefault("relevance", []).append({"policy": policy, "precision": p, "recall": r, "f1": f,
                                               "n": len(m)})
    # extraction metrics on articles both human and machine consider relevant
    e = a[a["relevant_YN"].map(_yn)].merge(ext, on="id")
    if len(e):
        Y = np.array([[1 if str(v).strip() not in ("", "0", "nan") else 0 for v in e[c]] for c in CAT_COLS]).T
        Yh = np.array([[1 if k in str(cs).split(";") else 0 for k in CATEGORIES] for cs in e["categories"]])
        per = precision_recall_fscore_support(Y, Yh, zero_division=0)
        out["categories"] = pd.DataFrame({"category": list(CATEGORIES), "precision": per[0], "recall": per[1],
                                          "f1": per[2], "support": per[3]})
        out["category_micro_f1"] = f1_score(Y, Yh, average="micro", zero_division=0)
        out["category_macro_f1"] = f1_score(Y, Yh, average="macro", zero_division=0)
        dm = e[e["direction_x"].astype(str).str.strip() != ""] if "direction_x" in e else e.iloc[0:0]
        if len(dm):
            out["direction_accuracy"] = float((dm["direction_x"].str.strip().str.lower() == dm["direction_y"]).mean())
            out["direction_kappa"] = float(cohen_kappa_score(dm["direction_x"].str.strip().str.lower(), dm["direction_y"]))
            out["direction_n"] = len(dm)
        om = e[e["grain_origin_x"].astype(str).str.strip() != ""] if "grain_origin_x" in e else e.iloc[0:0]
        if len(om):
            out["origin_accuracy"] = float((om["grain_origin_x"].str.strip().str.lower() == om["grain_origin_y"]).mean())
            out["origin_n"] = len(om)
    if "duplicate_pairs" in xl and "_pair_key" in xl:
        P = xl["duplicate_pairs"].fillna("").merge(xl["_pair_key"], on=["id_a", "id_b"])
        P = P[P["same_story_YN"].astype(str).str.strip() != ""]
        if len(P):
            t, pr = P["same_story_YN"].map(_yn).astype(int), P["machine_duplicate"].astype(int)
            p, r, f, _ = precision_recall_fscore_support(t, pr, average="binary", zero_division=0)
            out["duplicates"] = {"precision": p, "recall_on_sample": r, "f1": f, "n_pairs": len(P)}
    return out


def ranking_agreement(sis: pd.DataFrame, expert: pd.DataFrame) -> dict:
    m = sis[sis["eligible"]][["source", "rank"]].merge(expert, on="source")
    m = m[m["expert_rank"].notna()]
    if len(m) < 3:
        return {}
    rho, p = spearmanr(m["rank"], m["expert_rank"])
    return {"spearman_rho": rho, "p_value": p, "n_sources": len(m)}
