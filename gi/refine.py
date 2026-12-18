"""Stages 2-3: preprocessing and large-scale refinement.

Preprocessing  chunked and incremental: only articles not yet in `clean` are processed.
Deduplication  (i) exact: hash of normalised text; (ii) near: TF-IDF cosine similarity
               between articles published within +-window days. Articles are processed in
               date blocks, so cost grows linearly with corpus size; clusters are joined
               with union-find; the earliest article of a cluster is canonical.
Relevance      three tiers so that the LLM sees only what it must:
               T0 lexicon prefilter: no region and no grain term -> not relevant;
               T1 classifier (TF-IDF + logistic regression) trained on an LLM-labelled
                  seed sample; confident decisions are kept;
               T2 LLM for uncertain cases plus a random audit of confident ones.
               Without Claude the lexicon decision is used for all candidates.
"""
from __future__ import annotations

import hashlib
import html
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_fscore_support

from . import llm, store
from .config import fold, count_terms
LANGUAGES = ["", "english", "en", "eng", "romanian", "ro", "rum", "ron"]
from .config import (AUDIT_SHARE, CHUNK, CORPUS_START, LEX_GRAIN, LEX_GRAIN_STRONG, LEX_GRAIN_WEAK,
                     LEX_JUNK_PAGE, LEX_REGION, LEX_ROMANIA,
                     RELEVANCE_EFFORT, RELEVANCE_MODEL, SEED_LABELS, STUDY_END, UNCERTAIN_BAND)

# ---------------------------------------------------------------- preprocessing
_BOILER = [r"Copyright .*?(All rights reserved\.?)", r"\(END\) Dow Jones Newswires.*",
           r"Credit: .*", r"Click here.*", r"To read more.*"]
PUB_ALIASES = {r"dow jones institutional news": "Dow Jones Institutional News",
               r"^(the )?financial times.*": "Financial Times", r"reuters": "Reuters"}
_STOP = set("""a an the and or of to in on for at by with from as is are was were be been it its
this that these those has have had will would can could may might than then there their they
he she we you i not no but if into over under about after before also more most other such said
says per year week month""".split())


def clean_text(t: str) -> str:
    t = html.unescape(re.sub(r"<[^>]+>", " ", t or ""))
    for p in _BOILER:
        t = re.sub(p, " ", t, flags=re.S | re.I)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", t)).strip()


def norm_pub(p: str) -> str:
    s = (p or "").strip()
    for pat, name in PUB_ALIASES.items():
        if re.search(pat, s.lower()):
            return name
    return s or "Unknown"


def lemma_tokens(t: str) -> str:
    out = []
    for w in re.findall(r"[a-z]{3,}", t.lower()):
        if w in _STOP:
            continue
        for suf in ("ies", "es", "s"):
            if w.endswith(suf) and len(w) > 4:
                w = w[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.append(w)
    return " ".join(out)


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["title"] = df["title"].map(clean_text)
    df["body"] = df["body"].map(clean_text)
    df["publication"] = df["publication"].map(norm_pub)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date"].notna() & (df["title"].str.len() > 0)]
    df = df[(df["date"] >= CORPUS_START) & (df["date"] <= STUDY_END)]
    df = df[df["language"].fillna("").str.lower().isin(LANGUAGES)]
    df["date"] = df["date"].dt.date.astype(str)
    df["text"] = df["title"] + "\n\n" + df["body"]
    df["n_chars"] = df["text"].str.len()
    return df


def preprocess(progress=None) -> int:
    """Incremental: preprocess articles not yet in `clean`."""
    todo = store.missing_ids("articles", "clean")["id"].tolist()
    for s in range(0, len(todo), CHUNK):
        ids = todo[s:s + CHUNK]
        chunk = store.query("SELECT * FROM articles WHERE id IN (SELECT unnest(?))", [ids])
        store.upsert(_prep(chunk), "clean")
        if progress:
            progress(min(s + CHUNK, len(todo)), len(todo))
    n0, n1 = store.count("articles"), store.count("clean")
    store.set_funnel("collected", n0)
    store.set_funnel("after_preprocessing", n1, f"valid date, {CORPUS_START} to {STUDY_END}, English or Romanian")
    return n1


# ---------------------------------------------------------------- deduplication
def _norm_for_hash(t: str) -> str:
    return re.sub(r"\W+", "", t.lower())


def deduplicate(threshold: float = 0.80, window_days: int = 7, progress=None) -> pd.DataFrame:
    d = store.read("clean", ["id", "publication", "date", "title", "text", "n_chars"]).drop_duplicates("id")
    d = d.sort_values("date").reset_index(drop=True)
    d["hash"] = [hashlib.md5(_norm_for_hash(t).encode()).hexdigest() for t in d["text"]]
    parent = np.arange(len(d))

    def find(i):
        r = i
        while parent[r] != r:
            r = parent[r]
        while parent[i] != r:
            parent[i], i = r, parent[i]
        return r

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for idx in d.groupby("hash").indices.values():
        for j in idx[1:]:
            union(idx[0], j)
    n_after_exact = len({find(i) for i in range(len(d))})

    # Hashing features (no vocabulary in memory) on title + lead; duplicates share the lead.
    lead = (d["title"] + " " + d["text"].str.slice(0, 2000)).tolist()
    hv = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 21, alternate_sign=False,
                           stop_words="english", norm=None)
    X = TfidfTransformer(sublinear_tf=True).fit_transform(hv.transform(lead)).tocsr()
    days = (pd.to_datetime(d["date"]) - pd.Timestamp("2000-01-01")).dt.days.values
    # Copies of one story repeat its figures; different events report different figures.
    nums = [frozenset(re.findall(r"\d+(?:[.,]\d+)?", t[:2000])) for t in d["text"]]
    block = max(window_days, 7)
    starts = np.arange(days.min(), days.max() + 1, block) if len(d) else []
    for bi, b0 in enumerate(starts):
        core = np.where((days >= b0) & (days < b0 + block))[0]
        if len(core) == 0:
            continue
        ctx = np.where((days >= b0) & (days < b0 + block + window_days))[0]
        S = (X[core] @ X[ctx].T).tocoo()
        for a, c, v in zip(S.row, S.col, S.data):
            i, j = core[a], ctx[c]
            if i < j and v >= threshold and abs(days[i] - days[j]) <= window_days:
                ni, nj = nums[i], nums[j]
                if ni and nj and len(ni & nj) / len(ni | nj) < 0.5:
                    continue  # same wording, different figures: a different event
                union(i, j)
        if progress and bi % 20 == 0:
            progress(bi + 1, len(starts))

    d["cluster"] = [find(i) for i in range(len(d))]
    d = d.sort_values(["cluster", "date", "n_chars"], ascending=[True, True, False])
    d["is_canonical"] = ~d.duplicated("cluster")
    # similarity of each member to its cluster's canonical article (row labels = positions in X)
    canon_row = dict(zip(d.loc[d["is_canonical"], "cluster"], d.index[d["is_canonical"]]))
    rows_c = np.array([canon_row[c] for c in d["cluster"]])
    rows_i = d.index.values
    sim = np.asarray(X[rows_i].multiply(X[rows_c]).sum(1)).ravel()
    same_hash = d["hash"].values == d.loc[rows_c, "hash"].values
    d["similarity"] = np.where(d["is_canonical"], np.nan, np.round(sim, 3))
    d["dup_type"] = np.where(d["is_canonical"], "", np.where(same_hash, "exact", "near"))
    d["cluster_size"] = d.groupby("cluster")["id"].transform("size")
    d["cluster_sources"] = d.groupby("cluster")["publication"].transform("nunique")
    d["cluster"] = "C" + d["cluster"].astype(str)
    out = d[["id", "publication", "date", "cluster", "is_canonical", "dup_type", "similarity",
             "cluster_size", "cluster_sources"]].reset_index(drop=True)
    store.write(out, "dedup")
    store.set_funnel("after_exact_dedup", n_after_exact, "normalised-text hash")
    store.set_funnel("after_near_dedup", int(out["is_canonical"].sum()),
                     f"TF-IDF cosine >= {threshold} within {window_days} days, same figures")
    return out


# ---------------------------------------------------------------- relevance
REL_SYSTEM = """You screen news articles for a study of Romania's grain sector.
An article is RELEVANT if it contains information that directly or indirectly affects
Romanian grain/oilseed production, trade, prices, logistics, policy or competitiveness.
This includes: Romanian crops and exports; Constanta port, Danube logistics and transit of
Ukrainian grain through Romania; Black Sea shipping and security; EU or neighbouring-country
measures (e.g. import bans) affecting Romanian grain; competitor supply shocks (Russia,
Ukraine, Bulgaria) with an identifiable implication for Romania.
NOT RELEVANT: articles that only mention these words incidentally (e.g. Danube tourism,
energy, unrelated politics) or grain news with no plausible link to Romania/Black Sea.
Use AMBIGUOUS only when a human should decide."""

REL_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["relevant", "not_relevant", "ambiguous"]},
        "confidence": {"type": "number"},
        "link_type": {"type": "string", "enum": ["direct_romania", "transit_ukraine", "black_sea_regional",
                                                  "eu_policy", "global_market", "none"]},
        "reason": {"type": "string"},
    },
    "required": ["label", "confidence", "link_type", "reason"], "additionalProperties": False,
}
REL_OUT_TOKENS = 150


def _count(text: str, terms) -> int:
    return count_terms(fold(text), terms)


LEAD_WORDS = 150        # title + first 150 words count in full; the body is scaled to ~400 words


def lexicon_relevance(text: str, title: str = "", language: str = "") -> dict:
    """Full-text relevance (no LLM). Calibrated on 100 real crawled articles labelled by hand
    (60 for tuning, 40 held out): on the held-out set precision 0.72 / recall 0.87 for
    "relevant", against 0.50 / 0.80 for the earlier absolute-count rule, which let long war
    reports with a few grain words through. Rules:
    - the title and lead (first LEAD_WORDS words) count in full; body counts are scaled down
      for texts longer than ~400 words and capped, so length alone does not make a match;
    - generic farm words (harvest, crop, farmer) count half;
    - "relevant" needs a grain commodity in the title/lead that recurs in the body (or a short
      text), or a high density of commodity words; otherwise at most "ambiguous";
    - a Romanian-language article gets a small Romania-context bonus;
    - cookie walls / bot checks are not articles."""
    t = fold(text)
    words = t.split()
    w = max(len(words), 1)
    if count_terms(" ".join(words[:400]), LEX_JUNK_PAGE):
        return {"label": "not_relevant", "confidence": 0.0, "link_type": "none",
                "reason": "page text is a cookie wall / bot check, not the article"}
    lead = fold(title or "") + " " + " ".join(words[:LEAD_WORDS])
    gs, gw = count_terms(t, LEX_GRAIN_STRONG), count_terms(t, LEX_GRAIN_WEAK)
    gs_l, gw_l = count_terms(lead, LEX_GRAIN_STRONG), count_terms(lead, LEX_GRAIN_WEAK)
    ro, reg = count_terms(t, LEX_ROMANIA), count_terms(t, LEX_REGION)
    ro_l, reg_l = count_terms(lead, LEX_ROMANIA), count_terms(lead, LEX_REGION)
    k = min(1.0, 400 / w)
    G = gs_l + 0.5 * gw_l + (min(gs, 12) + 0.5 * min(gw, 12)) * k
    C = (ro_l + 0.6 * reg_l + (min(ro, 12) + 0.6 * min(reg, 12)) * k
         + (0.5 if (language or "").lower() == "romanian" else 0.0))
    score = (1 - np.exp(-C / 2)) * (1 - np.exp(-G / 2))
    on_topic = (gs_l >= 1 and (gs >= 2 or w < 300)) or gs * 1000 / w >= 6
    if not on_topic and score >= 0.3:
        score = 0.299
    label = "relevant" if score >= 0.3 else ("ambiguous" if score >= 0.15 else "not_relevant")
    link = "direct_romania" if ro else ("black_sea_regional" if reg else "none")
    return {"label": label, "confidence": round(float(score), 3), "link_type": link,
            "reason": f"lead: Romania={ro_l}, region={reg_l}, grain={gs_l}+{gw_l} weak; body: Romania={ro}, "
                      f"region={reg}, grain={gs}+{gw} weak; {w} words"}


# What a GDELT query guarantees about the article body (it searches the full text):
# (Romania term, regional term, grain term)
QUERY_CONTEXT = {"romania_grain": (1, 0, 1), "romanian_sources": (2, 0, 1), "reuters": (0.5, 0.5, 1),
                 "black_sea_routes": (0, 1, 1)}
BODY_WEIGHT = 0.6     # a body term known only from the query counts this much of a headline term


def headline_relevance(title: str, queries) -> dict:
    """Relevance of a headline-only article (link-level GDELT item). The matched queries tell
    what the body contains; the headline must itself be on topic (grain, region or an
    agri-market word), otherwise the body mention is taken as passing."""
    from .config import LEX_AGRI_MARKET, LEX_OFFTOPIC
    t = fold(title or "")
    if count_terms(t, LEX_OFFTOPIC):
        return {"label": "not_relevant", "confidence": 0.0, "link_type": "none",
                "reason": "headline is food / lifestyle, not market news"}
    ro, reg, gr = _count(t, LEX_ROMANIA), _count(t, LEX_REGION), _count(t, LEX_GRAIN)
    agri = count_terms(t, LEX_AGRI_MARKET)
    ctx = np.max([QUERY_CONTEXT.get(q, (0, 0, 0)) for q in (queries or [])] or [(0, 0, 0)], axis=0)
    if gr + agri == 0 and reg == 0:
        return {"label": "not_relevant", "confidence": 0.0, "link_type": "none",
                "reason": "headline has no grain, agri-market or regional term (body match only)"}
    ro_e, reg_e = ro + BODY_WEIGHT * ctx[0], reg + BODY_WEIGHT * ctx[1]
    gr_e = gr + BODY_WEIGHT * ctx[2] + 0.7 * min(agri, 2)
    score = (1 - np.exp(-(ro_e * 1.0 + reg_e * 0.6) / 2)) * (1 - np.exp(-gr_e / 2))
    label = "relevant" if score >= 0.22 else ("ambiguous" if score >= 0.12 else "not_relevant")
    if gr + agri == 0 and label == "relevant":      # regional headline without a market word
        label = "ambiguous"
    link = "direct_romania" if (ro or ctx[0] >= 1) else ("black_sea_regional" if (reg or ctx[1]) else "none")
    return {"label": label, "confidence": round(float(score), 3), "link_type": link,
            "reason": f"headline: Romania={ro}, region={reg}, grain={gr}, agri-market={agri}; "
                      f"query context {','.join(sorted(queries or []))}"}


def _rel_user(t: str) -> str:
    return f"Article:\n{t[:12000]}"


def candidates() -> pd.DataFrame:
    """Canonical articles that pass the T0 lexicon prefilter."""
    d = store.query("SELECT c.id, c.text, c.title, c.url, c.channel, c.language FROM clean c JOIN dedup d ON c.id = d.id "
                    "WHERE d.is_canonical")
    d = d.drop_duplicates("id").reset_index(drop=True)
    qmap = {}
    if (d["channel"] == "gdelt_meta").any() and store.exists("frontier"):
        f = store.query("SELECT url, query FROM frontier")
        qmap = f.groupby("url")["query"].agg(lambda x: sorted(set(x))).to_dict()
    lx = [headline_relevance(ti, qmap.get(u, [])) if ch == "gdelt_meta" else lexicon_relevance(t, ti, lg)
          for t, ti, u, ch, lg in zip(d["text"], d["title"], d["url"], d["channel"], d["language"])]
    d["lex_score"] = [x["confidence"] for x in lx]
    d["lex"] = lx
    return d


def plan_relevance(method: str) -> dict:
    """Cost estimate for the LLM part of relevance screening (before running it)."""
    d = candidates()
    cand = d[d["lex_score"] > 0.02]
    n_llm = min(len(cand), SEED_LABELS) + int(0.25 * max(0, len(cand) - SEED_LABELS))
    sample = cand["text"].sample(min(len(cand), 200), random_state=0).map(_rel_user).tolist() if len(cand) else []
    est = llm.estimate_cost(REL_SYSTEM, sample, RELEVANCE_MODEL, REL_OUT_TOKENS) if sample else {}
    if est and len(sample):
        f = n_llm / len(sample)
        est = {**est, "requests": n_llm, "usd_standard": round(est["usd_standard"] * f, 2),
               "usd_batch": round(est["usd_batch"] * f, 2)}
    return {"canonical": len(d), "candidates": len(cand), "expected_llm_requests": n_llm, "estimate": est}


def screen_relevance(method: str = "auto", progress=None) -> pd.DataFrame:
    d = candidates()
    use_llm = (method == "llm") or (method == "auto" and llm.available())
    pre = d["lex_score"] <= 0.02
    res = pd.DataFrame({"id": d["id"], "label": "not_relevant", "confidence": 1.0, "link_type": "none",
                        "reason": "T0 prefilter: no region or grain terms", "method": "T0_lexicon"})
    cand = d[~pre].reset_index(drop=True)
    store.set_funnel("prefilter_candidates", len(cand), "T0 lexicon prefilter")
    if not use_llm or len(cand) == 0:
        lx = pd.DataFrame(list(cand["lex"]))
        res.loc[res["id"].isin(cand["id"]), ["label", "confidence", "link_type", "reason"]] = \
            lx.set_index(cand["id"]).loc[res.loc[res["id"].isin(cand["id"]), "id"]].values
        res.loc[res["id"].isin(cand["id"]), "method"] = "lexicon"
        res.attrs["classifier"] = None
    else:
        res = _tiered(cand, res, progress)
    res["manual_label"] = ""
    store.write(res, "relevance")
    store.set_funnel("relevant", int((res["label"] == "relevant").sum()),
                     f"ambiguous={int((res['label'] == 'ambiguous').sum())} pending review")
    return res


def _tiered(cand: pd.DataFrame, res: pd.DataFrame, progress) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = len(cand)
    # seed sample stratified by lexicon score so that rare positives are represented
    q = pd.qcut(cand["lex_score"].rank(method="first"), min(5, n), labels=False)
    seed = cand.groupby(q, group_keys=False).apply(
        lambda g: g.sample(min(len(g), max(1, SEED_LABELS // 5)), random_state=0)).index.values
    lab = {}

    def ask(idx):
        out = llm.run_many(REL_SYSTEM, [_rel_user(cand.at[i, "text"]) for i in idx], REL_SCHEMA,
                           RELEVANCE_MODEL, RELEVANCE_EFFORT, 800, progress)
        for i, r in zip(idx, out):
            lab[i] = r if "_error" not in r else {**cand.at[i, "lex"], "reason": "LLM error; lexicon: " + r["_error"]}

    ask(list(seed))
    clf_info = None
    y = np.array([1 if lab[i]["label"] in ("relevant", "ambiguous") else 0 for i in seed])
    if n > len(seed) and 0 < y.sum() < len(y):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True,
                              stop_words="english")
        X = vec.fit_transform(cand["text"].str.slice(0, 6000))
        clf = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced")
        cv = cross_val_predict(clf, X[seed], y, cv=5, method="predict_proba")[:, 1]
        p, r, f, _ = precision_recall_fscore_support(y, (cv >= 0.5).astype(int), average="binary", zero_division=0)
        clf_info = {"seed_size": int(len(seed)), "cv_precision": p, "cv_recall": r, "cv_f1": f}
        clf.fit(X[seed], y)
        prob = clf.predict_proba(X)[:, 1]
        rest = np.setdiff1d(np.arange(n), seed)
        unc = rest[(prob[rest] > UNCERTAIN_BAND[0]) & (prob[rest] < UNCERTAIN_BAND[1])]
        conf = np.setdiff1d(rest, unc)
        audit = rng.choice(conf, int(np.ceil(AUDIT_SHARE * len(conf))), replace=False) if len(conf) else []
        ask(list(unc) + list(audit))
        for i in conf:
            if i not in lab:
                lab[i] = {"label": "relevant" if prob[i] >= 0.5 else "not_relevant",
                          "confidence": float(max(prob[i], 1 - prob[i])), "link_type": "none",
                          "reason": f"T1 classifier p={prob[i]:.2f}", "_tier": "T1_classifier"}
        if len(audit):
            agree = np.mean([(prob[i] >= 0.5) == (lab[i]["label"] in ("relevant", "ambiguous")) for i in audit])
            clf_info.update({"audit_n": int(len(audit)), "audit_agreement": float(agree),
                             "uncertain_sent_to_llm": int(len(unc)), "confident_kept": int(len(conf) - len(audit))})
    else:
        ask([i for i in range(n) if i not in lab])
    rows = []
    for i in range(n):
        r = lab[i]
        rows.append({"id": cand.at[i, "id"], "label": r["label"], "confidence": r.get("confidence", np.nan),
                     "link_type": r.get("link_type", ""), "reason": r.get("reason", ""),
                     "method": r.get("_tier", "T2_llm:" + RELEVANCE_MODEL)})
    t = pd.DataFrame(rows).set_index("id")
    res = res.set_index("id")
    res.loc[t.index, t.columns] = t
    res = res.reset_index()
    store.write(pd.DataFrame([clf_info or {}]), "relevance_classifier")
    return res


def final_relevant_ids(rel: pd.DataFrame) -> set:
    lab = np.where(rel["manual_label"].fillna("").astype(str).str.len() > 0, rel["manual_label"], rel["label"])
    return set(rel["id"][lab == "relevant"])
