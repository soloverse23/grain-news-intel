# Grain News Market Intelligence

Research prototype for the study *From news to market intelligence: a comparative NLP analysis
of Romania's grain trade*. It implements the study's eight-stage methodology and the analytical
engine used to test whether quantified news relates to market prices and trader decisions.

## Stages

| Stage | Module | Output |
|---|---|---|
| 1 Data collection | `gi/ingest.py` (ProQuest TXT/RIS/CSV/XLSX/HTML exports), `gi/crawler.py` (topic-driven: GDELT DOC 2.0, RSS, robots.txt respected) | unified article table |
| 2 Preprocessing | `gi/refine.py` | cleaned corpus in the study window |
| 3 Refinement | `gi/refine.py` | exact/near-duplicate clusters; relevance decisions with reasons; manual review of ambiguous cases |
| 4 Extraction | `gi/extract.py` | per-article JSON: entities, events, categories, grain origin, market impact; topics |
| 5 Source evaluation | `gi/sources.py` | Source Intelligence Score (relevance, specificity, non-redundancy; optional timeliness and market alignment), shrinkage for small samples, sensitivity analysis |
| 6 Quantification | `gi/indicators.py` | GNI(c,t), Market Signal Index, Risk Index |
| 7 Validation | `gi/validation.py` | blind annotation workbook; P/R/F1, Cohen's kappa, duplicate precision/recall, ranking agreement |
| 8 Framework | `gi/analysis.py`, `gi/model.py`, `gi/decisions.py`, `gi/decision.py` | lead-lag, event study, Granger, risk-volatility; one model per decision and instrument; recommendations with empirical confidence |

Decisions (core: sales timing, procurement timing, hedge ratio, storage vs. shipment, volatility and
logistics risk; custom decisions can be added in the interface) are linked to observable price
outcomes and evaluated out of sample in a purged walk-forward design against no-news baselines,
including a price-only ablation model.

## Run

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Claude (structured-output extraction and relevance screening) is optional: provide an API key in
*Settings* or sign in with `ant auth login`. Without it, a transparent lexicon baseline with the same
output schema is used. Model names: `GI_EXTRACTION_MODEL`, `GI_RELEVANCE_MODEL` (default `claude-opus-5-5`).

All data, caches, trained models and reports are written to `workspace/` (excluded from version
control: exported article text is licensed content).

## Demonstration data

*Overview → Load demonstration data* generates a synthetic corpus in ProQuest export format
(fictional sources) and synthetic prices with a planted, delayed news effect (positive control).
It exercises every stage. Results on this data have no empirical meaning.


## Website (Vercel)

The interactive app (Streamlit) needs a running Python server. For a public website the
same nine-step flow is exported as a static page, with all charts and the "Ask the system"
replays precomputed:

    python -m gi.site crawl      # or: demo
    git add site && git commit -m "Update website" && git push

Vercel serves the `site/` folder (see `vercel.json`): import the GitHub repository in
Vercel, keep the defaults, deploy. Rebuild and push after each new analysis run.
The page shows headlines, dates and source names only; no article text is published.
