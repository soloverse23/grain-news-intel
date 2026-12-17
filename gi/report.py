"""Reports: Excel workbook (all tables) and an academic HTML report (methods + results)."""
from __future__ import annotations

import html
import io
from datetime import date

import numpy as np
import pandas as pd

from . import charts, store
from .config import CATEGORIES
from .decisions import load_all
from .engine import frames, load_engine, load_sis, summary_table
from .indicators import gni
from .sources import LABELS


def excel() -> bytes:
    sis, eng = load_sis(), load_engine()
    d, panel = frames()
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        store.read("funnel").to_excel(w, sheet_name="1_refinement_funnel", index=False)
        rel = store.read("relevance")
        rel.to_excel(w, sheet_name="2_relevance", index=False)
        cols = ["id", "date", "publication", "title", "summary", "categories", "primary_category",
                "event_types", "grain_origin", "impact_commodity", "direction", "intensity", "signal",
                "specificity", "risk_flag", "opportunity_flag", "method"]
        d[[c for c in cols if c in d.columns]].to_excel(w, sheet_name="3_extraction", index=False)
        tp = store.read("topics")
        if not tp.empty:
            tp.groupby(["topic", "topic_label"]).size().rename("articles").reset_index().to_excel(
                w, sheet_name="4_topics", index=False)
        if sis:
            t = sis["table"].drop(columns=[c for c in sis["table"].columns if c.startswith("n_")])
            t.to_excel(w, sheet_name="5_source_scores", index=False)
            if not sis["sensitivity"].empty:
                sis["sensitivity"].to_excel(w, sheet_name="5b_sis_sensitivity", index=False)
        for f, name in (("M", "6_GNI_monthly"), ("Q", "6_GNI_quarterly"), ("Y", "6_GNI_yearly")):
            gni(d, f).to_excel(w, sheet_name=name)
        panel.to_excel(w, sheet_name="7_weekly_indicators")
        if eng:
            summary_table(eng).to_excel(w, sheet_name="8_decision_summary", index=False)
            rows = []
            for (k, inst), it in eng["decisions"].items():
                m = it["metrics"].copy(); m.insert(0, "decision", k); m.insert(1, "instrument", inst)
                rows.append(m)
            pd.concat(rows).to_excel(w, sheet_name="8b_model_metrics", index=False)
            ev = []
            for inst, e in eng["evidence"].items():
                ll = e["lead_lag"].copy(); ll.insert(0, "instrument", inst); ev.append(ll)
            pd.concat(ev).to_excel(w, sheet_name="9_lead_lag", index=False)
            eng["event_study"]["tests"].to_excel(w, sheet_name="9b_event_study", index=False)
            gr = []
            for inst, e in eng["evidence"].items():
                g = e["granger"].copy(); g.insert(0, "instrument", inst); gr.append(g)
            pd.concat(gr).to_excel(w, sheet_name="9c_granger", index=False)
    return buf.getvalue()


# ---------------------------------------------------------------- HTML report
CSS = """body{font-family:Georgia,'Times New Roman',serif;max-width:880px;margin:40px auto;color:#222;
line-height:1.5;font-size:15px}h1{font-size:24px;font-weight:normal;margin-bottom:4px}
h2{font-size:18px;font-weight:normal;border-bottom:1px solid #ccc;padding-bottom:3px;margin-top:34px}
h3{font-size:15px;font-style:italic;font-weight:normal}table{border-collapse:collapse;font-size:12.5px;
margin:8px 0 4px}th,td{padding:3px 8px;text-align:right}th{border-top:1.5px solid #222;
border-bottom:1px solid #222;font-weight:normal}tr:last-child td{border-bottom:1.5px solid #222}
td:first-child,th:first-child{text-align:left}.cap{font-size:12.5px;color:#555;margin-bottom:18px}
.note{font-size:12.5px;color:#555;border-left:2px solid #ccc;padding-left:10px}code{font-size:13px}"""


def _t(df: pd.DataFrame, cap: str, n: int, digits: int = 3) -> str:
    f = df.copy()
    for c in f.columns:
        if pd.api.types.is_float_dtype(f[c]):
            f[c] = f[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    return f"<p class='cap'><b>Table {n}.</b> {html.escape(cap)}</p>" + f.to_html(index=False, border=0, escape=True)


def _f(fig, cap: str, n: int, first: bool) -> str:
    return (fig.to_html(full_html=False, include_plotlyjs="inline" if first else False,
                        config={"displayModeBar": False})
            + f"<p class='cap'><b>Figure {n}.</b> {html.escape(cap)}</p>")


def academic_html(demo: bool = False) -> str:
    sis, eng = load_sis(), load_engine()
    d, panel = frames()
    funnel = store.read("funnel")
    method = d["method"].iloc[0] if len(d) else ""
    T, F = [0], [0]

    def t(df, cap, digits=3):
        T[0] += 1
        return _t(df, cap, T[0], digits)

    def f(fig, cap):
        F[0] += 1
        return _f(fig, cap, F[0], F[0] == 1)

    out = [f"<html><head><meta charset='utf-8'><title>Grain news market intelligence: results</title>"
           f"<style>{CSS}</style></head><body>",
           "<h1>From news to market intelligence: methods and results</h1>",
           f"<p class='cap'>Generated {date.today().isoformat()}. Extraction method: {html.escape(method)}.</p>"]
    if demo:
        out.append("<p class='note'>Synthetic demonstration data (positive control with a planted news effect). "
                   "Results illustrate the procedure and have no empirical meaning.</p>")

    out.append("<h2>1. Data refinement</h2><p>Articles pass through preprocessing, exact and near-duplicate "
               "removal (normalised-text hash; TF-IDF cosine similarity within a 7-day window) and relevance "
               "screening. Counts after each step:</p>")
    out.append(t(funnel, "Refinement funnel."))

    out.append("<h2>2. Information extraction and indicators</h2>")
    g = gni(d, "Q")
    out.append("<p>The Grain News Indicator is the share of unique relevant articles in category <i>c</i> "
               "during period <i>t</i>: GNI(c,t) = N(c,t) / N(t). Articles may belong to several categories.</p>")
    out.append(f(charts.lines(g, list(CATEGORIES), ytitle="share of articles", names=CATEGORIES),
                 "Quarterly Grain News Indicator by category."))
    out.append(t(g.reset_index().round(3), "Quarterly GNI.", 3))
    out.append("<p>The Market Signal Index aggregates coded market impact: MSI(k,w) = Σ d·I·w<sub>s</sub>, "
               "with direction d ∈ {−1,0,1}, intensity I ∈ {0..3} and source weight w<sub>s</sub> = 0.5 + SIS.</p>")

    if sis:
        tb = sis["table"]
        crit = sis["criteria"]
        out.append("<h2>3. Source evaluation</h2><p>Criteria: " + "; ".join(LABELS[c] for c in crit) +
                   ". Each criterion is shrunk towards the corpus mean (empirical Bayes) and min-max "
                   "normalised across sources with at least five relevant articles; SIS is the weighted mean "
                   f"(weights {', '.join(f'{LABELS[c]} {w:.2f}' for c, w in sis['weights'].items())}).</p>")
        cols = ["source", "articles", "relevant_articles"] + [f"raw_{c}" for c in crit] + ["SIS", "rank"]
        out.append(t(tb[cols].rename(columns={f"raw_{c}": LABELS[c] for c in crit}), "Source Intelligence Score."))
        out.append(f(charts.criteria(tb, crit, LABELS), "Weighted contribution of each criterion to SIS."))
        if sis["sensitivity_stats"]:
            s = sis["sensitivity_stats"]
            out.append(f"<p>Robustness: under {s['draws']} random weight vectors (Dirichlet(1,…,1)) the mean "
                       f"Kendall τ between the baseline and perturbed rankings is {s['mean_kendall_tau']:.2f} "
                       f"(5th percentile {s['p05_kendall_tau']:.2f}).</p>")
            out.append(t(sis["sensitivity"], "Rank stability under weight perturbation."))

    if eng:
        out.append("<h2>4. Relationship between news indicators and prices</h2>")
        for inst, e in eng["evidence"].items():
            if e["lead_lag"].empty:
                continue
            out.append(f(charts.lead_lag(e["lead_lag"]), f"{inst}: correlation between weekly MSI and returns "
                         "k weeks later (red: p < 0.05). Positive k: news precedes price changes."))
        es = eng["event_study"]
        if not es["path"].empty:
            out.append(f(charts.event_path(es["path"]), "Event study: mean cumulative abnormal return around "
                         "publication of articles with intensity ≥ 2 (constant-mean model)."))
            out.append(t(es["tests"], "Event-study window tests (cross-sectional t-test).", 4))
        gr = pd.concat([e["granger"].assign(instrument=i) for i, e in eng["evidence"].items() if not e["granger"].empty])
        if len(gr):
            out.append(t(gr[gr["lag"].isin([1, 2])][["instrument", "hypothesis", "lag", "F", "p_value"]],
                         "Granger causality tests (selected lags)."))

        out.append("<h2>5. Decision models</h2><p>Each decision is a binary question linked to an observable "
                   "outcome. Models are evaluated in a purged expanding-window walk-forward design; all figures "
                   "are out-of-sample. News-based methods are compared with no-news baselines, including a "
                   "price-only model estimated under the same protocol (ablation).</p>")
        dd = pd.DataFrame([{"decision": x.name, "question": x.question, "label (=1 if)": x.describe_label(),
                            "action if 1": x.action_if_true, "action if 0": x.action_if_false} for x in load_all()])
        out.append(t(dd, "Decision definitions."))
        st = summary_table(eng)
        st["bal_acc_95ci"] = st["bal_acc_95ci"].map(lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]")
        out.append(t(st, "Out-of-sample performance: selected news model vs. best no-news baseline."))
        out.append("<p class='note'>Model selection among news models uses the same out-of-sample period "
                   "and therefore slightly favours the selected model; the news rule involves no selection. q-values are Benjamini–Hochberg "
                   "adjusted p-values of the paired block-bootstrap test against the best no-news baseline, across "
                   "all decision × instrument pairs. Hyper-parameters are tuned inside each training window "
                   "(nested, purged).</p>")
    out.append("<h2>6. Limitations</h2><p>Indicators measure reported developments, not their economic "
               "severity. Publication dates have daily resolution. Futures prices are a proxy for physical "
               "Romanian prices. Weekly and daily sample sizes limit statistical power; results should be read as "
               "evidence of association, not proof of causation.</p></body></html>")
    return "\n".join(out)
