"""Synthetic demonstration data (positive control). NOT EMPIRICAL.

Generates (a) ProQuest-format text exports from a fictional set of news sources and
(b) synthetic daily price series in which news events have a built-in price effect.
The purpose is to exercise every stage of the pipeline end to end. Any correlation
found on this data is there by construction and has no empirical meaning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import WORKSPACE

SAMPLE_DIR = WORKSPACE / "samples"

# name: (stories per month, relevance rate, specificity 0-1, lag days, originality 0-1, signal noise)
SOURCES = {  # all fictional
    "Danube Wire": (9, 0.85, 0.8, 0, 0.9, 0.10),
    "Euxine Markets Daily": (2, 0.75, 0.7, 1, 0.8, 0.10),
    "Black Sea Grain Monitor": (4, 0.95, 0.95, 0, 0.95, 0.05),
    "Brussels Agri Brief": (2, 0.80, 0.6, 2, 0.6, 0.15),
    "Continental Gazette": (1.5, 0.55, 0.4, 2, 0.6, 0.25),
    "Gulf Trade Digest": (4, 0.60, 0.5, 3, 0.1, 0.20),
    "Company Snippets": (5, 0.20, 0.3, 4, 0.2, 0.40),
    "Romania Business Wire": (3, 0.90, 0.7, 1, 0.7, 0.15),
    "Iberian Finance Notes": (2, 0.50, 0.4, 2, 0.3, 0.30),
    "Carpathian Farm Journal": (3, 0.90, 0.85, 0, 0.8, 0.08),
    "Port Constanta Bulletin": (2, 0.90, 0.75, 1, 0.7, 0.12),
    "Global Commodity Echo": (6, 0.50, 0.4, 3, 0.2, 0.35),
}

# Anchor events (dates approximate public chronology; wording is synthetic).
ANCHORS = [
    ("2022-02-24", "geopolitics", "wheat", 1, 3, "Russia invades Ukraine; Black Sea grain shipments halted"),
    ("2022-03-10", "logistics", "wheat", 1, 2, "Ukrainian grain diverted to Constanta as Black Sea ports blocked; congestion builds"),
    ("2022-05-14", "policy", "wheat", 1, 3, "India imposes wheat export ban, tightening global supply"),
    ("2022-07-22", "logistics", "wheat", -1, 3, "Black Sea Grain Initiative signed; shipments to resume from Ukrainian ports"),
    ("2022-08-15", "production", "corn", 1, 2, "Drought cuts Romanian corn harvest forecast"),
    ("2023-04-15", "policy", "wheat", -1, 2, "Neighbouring states ban Ukrainian grain imports; Romanian farmers protest over price pressure"),
    ("2023-07-17", "geopolitics", "wheat", 1, 3, "Russia terminates the Black Sea Grain Initiative"),
    ("2023-07-24", "geopolitics", "wheat", 1, 3, "Drone attack hits Danube port of Reni near Romanian border"),
    ("2023-09-20", "policy", "corn", -1, 1, "Romania introduces import licensing for Ukrainian grain"),
    ("2023-10-20", "logistics", "wheat", -1, 2, "Ukraine's own Black Sea corridor resumes record shipments"),
    ("2024-03-10", "production", "wheat", -1, 2, "Russia raises wheat crop estimate; ample Black Sea supply"),
    ("2024-07-20", "production", "corn", 1, 2, "Heatwave and drought damage Romanian corn crop"),
    ("2024-09-15", "opportunity", "wheat", -1, 1, "Constanta port announces grain terminal capacity expansion"),
    ("2025-02-15", "policy", "wheat", 1, 2, "Russia sets wheat export quota below last season"),
    ("2025-06-10", "production", "wheat", -1, 2, "Romania expects strong wheat harvest after favourable rain"),
    ("2025-11-05", "geopolitics", "wheat", 1, 2, "Drone debris found in Romania after attack on Izmail port"),
    ("2026-03-12", "trade", "wheat", 1, 2, "Egypt tender demand surges; Romanian wheat wins large share"),
    ("2026-07-15", "production", "corn", 1, 2, "Dry weather cuts EU corn outlook, Romania worst hit"),
    ("2026-09-22", "logistics", "wheat", -1, 1, "Danube water levels recover; barge traffic to Constanta eases"),
]

TEMPLATES = {
    ("production", 1): [
        "Traders said {comm} supply is tightening after drought and heat damage in {country}. Analysts cut the {comm} harvest estimate by {q1} million tonnes to {q2} million tonnes, a lower output than expected.",
        "Dry weather in {country} damaged the {comm} crop; the agriculture ministry lowered its output forecast to {q2} million tonnes, {q1} million below last month, and exporters at Constanta offered less.",
        "Frost and a lack of rain hurt {comm} fields across {country}; a crop shortage is feared and estimates were cut by {q1} million tonnes.",
    ],
    ("production", -1): [
        "Favourable rain lifted crop prospects in {country}. Analysts raised the {comm} harvest forecast by {q1} million tonnes to a record {q2} million tonnes, signalling ample supply for Black Sea exporters, including Romania.",
        "A bumper {comm} harvest is expected in {country} after good weather; the estimate was raised to {q2} million tonnes, adding ample supply for Romanian and Black Sea grain markets.",
        "Farmers in {country} report a strong harvest of {comm}; output is seen {q1} million tonnes above last year, an abundant crop for Black Sea grain trade.",
    ],
    ("logistics", 1): [
        "Congestion at Constanta and on the Danube disrupted grain shipments from Romania, with vessel queues of {n} ships. Port operators halted some {comm} loadings.",
        "Low water on the Danube halted barge traffic; {comm} cargoes for Constanta were delayed and {n} vessels waited, disrupting Romanian grain exports.",
        "A strike at the port of Constanta suspended {comm} loadings for days, with {n} ships in the queue and Black Sea grain flows disrupted.",
    ],
    ("logistics", -1): [
        "Grain shipments resume as the Black Sea corridor reopens; {n} vessels loaded {q1} million tonnes of {comm} at Constanta and Danube ports this month, easing the backlog for Romanian exporters.",
        "The backlog at Constanta eased: {n} ships cleared and {comm} loadings resumed at full pace, improved logistics for Romanian grain.",
        "Danube barge traffic recovered after water levels rose; {comm} deliveries to Constanta resume and freight costs ease for Romanian exporters.",
    ],
    ("geopolitics", 1): [
        "A drone attack on Ukrainian Danube port infrastructure near Romania disrupted Black Sea grain trade. Insurers raised war-risk premiums and some {comm} shipments were suspended.",
        "Missile strikes near Black Sea ports raised security risks; {comm} shipments past Romania were suspended and war-risk insurance rose.",
        "Naval mines found near the shipping lane to Constanta halted some {comm} traffic; Black Sea grain trade disrupted as insurers raised premiums.",
    ],
    ("geopolitics", -1): [
        "Security in the Black Sea improved and shipping insurers eased war-risk premiums; grain flows via the corridor and Romanian ports resume, with {n} ships carrying {comm}.",
        "A de-escalation agreement eased risks for Black Sea shipping; {comm} cargoes via Romania resume and insurers lowered premiums.",
        "Shipping lanes to Constanta reopened after the security alert was lifted; {comm} exports resume and war-risk premiums ease.",
    ],
    ("policy", 1): [
        "{country} announced an export ban and quota on {comm}, restricting Black Sea grain supply to world markets. Importers sought alternative origins including Romania.",
        "{country} restricted {comm} exports with new licences and a quota of {q1} million tonnes, a cut in Black Sea supply; buyers turned to Romanian grain.",
        "Authorities in {country} suspended {comm} export licences, a restriction that tightens Black Sea grain supply and supports Romanian offers.",
    ],
    ("policy", -1): [
        "Officials lifted restrictions on {comm} trade, which adds supply; Romanian farmers said imports of Ukrainian grain, {q1} million tonnes, pressure local grain prices amid oversupply.",
        "{country} lifted its {comm} export quota, releasing {q1} million tonnes into Black Sea markets; Romanian exporters expect ample competition.",
        "The EU eased import rules for Ukrainian {comm}; Romanian traders warn of oversupply as {q1} million tonnes enter the market.",
    ],
    ("trade", 1): [
        "Strong demand from importers: Egypt bought {q1} million tonnes of Black Sea {comm} in a tender, and Romanian {comm} traded at a firm FOB premium as demand surges.",
        "Tender demand surged as Algeria and Egypt bought Black Sea {comm}; Romanian offers firm at a premium on strong demand.",
        "Buyers from Asia booked {q1} million tonnes of Romanian {comm}; FOB prices at Constanta firm on strong demand.",
    ],
    ("trade", -1): [
        "Weak demand for Black Sea grain: tender purchases fell to {q1} thousand tonnes and exporters at Constanta lowered {comm} FOB offers on oversupply from Romania and Ukraine.",
        "Importers held back; demand for Romanian {comm} was weak and FOB offers at Constanta fell as stocks remain ample.",
        "A tender for Black Sea {comm} drew few buyers; weak demand lowered Romanian export prices amid oversupply.",
    ],
    ("opportunity", 1): [
        "Investment: a new terminal contract will expand grain capacity at Constanta, Romania, by {q1} million tonnes a year, supporting {comm} exports amid strong demand.",
        "A trading house signed a long-term contract for Romanian {comm}, a deal that adds firm demand of {q1} million tonnes a year.",
        "New buyers in North Africa agreed a supply deal for Romanian {comm}; demand for Black Sea grain firms.",
    ],
    ("opportunity", -1): [
        "Investment: Black Sea operators agreed a deal to expand {comm} storage capacity in Romania by {q1} million tonnes, adding ample handling space and oversupply of terminal capacity.",
        "A new grain terminal at Constanta adds {q1} million tonnes of capacity; ample handling space eases bottlenecks for Romanian {comm}.",
        "Investors expand silo capacity in Romania by {q1} million tonnes, easing storage constraints for {comm} and adding supply flexibility.",
    ],
}

# How strongly the text signals the size of the move (real reports carry such cues).
INTENSITY_CUES = {
    1: ["Traders described the market impact as limited.", "Analysts called the change modest.",
        "The effect on prices is seen as slight."],
    2: ["Traders called the development significant.", "Analysts described the move as sharp.",
        "Market participants expect a marked price reaction."],
    3: ["Traders called it a major shock to the market.", "Analysts described the impact as severe.",
        "Dealers spoke of a dramatic turn in the market."],
}

IRRELEVANT = [
    "Danube river cruise operators report record tourism season in Romania and Hungary.",
    "Romania's central bank keeps interest rates unchanged as inflation slows.",
    "Bucharest property market sees rising office demand from technology firms.",
    "Energy company announces offshore gas project in the Romanian Black Sea.",
    "Football: Romanian club qualifies for European competition after penalty shootout.",
    "Automaker expands car plant in Romania, adding hundreds of jobs.",
    "Ukrainian grain storage startup raises funding to expand in Asia.",
]


def _text(cat, d, comm, country, rng, intensity=1):
    t = rng.choice(TEMPLATES[(cat, d)]) + " " + rng.choice(INTENSITY_CUES[int(min(3, max(1, intensity)))])
    return t.format(comm=comm, country=country, q1=round(rng.uniform(0.3, 3.0), 1),
                    q2=round(rng.uniform(5, 15), 1), n=int(rng.integers(20, 120)))


def generate(seed: int = 7, start="2017-01-02", end="2024-12-31", effect_size: float = 0.03,
             events_per_day: float = 0.45) -> dict:
    """effect_size: planted log-price impact per unit of event intensity (0 = no effect)."""
    rng = np.random.default_rng(seed)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(start, end, freq="D")
    # --- events: anchors + background
    ev = [dict(date=pd.Timestamp(a), cat=c, comm=k, dir=d, intensity=i, headline=h)
          for a, c, k, d, i, h in ANCHORS]
    cats = list({k[0] for k in TEMPLATES})
    for day in days:
        if rng.random() < events_per_day:
            c = rng.choice(cats)
            d = int(rng.choice([-1, 1]))
            comm = rng.choice(["wheat", "wheat", "corn", "rapeseed", "sunflower"])
            ev.append(dict(date=day, cat=c, comm=comm, dir=d, intensity=int(rng.choice([1, 1, 1, 2, 2, 3])),
                           headline=None))
    ev = pd.DataFrame(ev).sort_values("date").reset_index(drop=True)
    ev[["date", "cat", "comm", "dir", "intensity"]].to_csv(SAMPLE_DIR / "demo_events_truth.csv", index=False)

    # --- prices with built-in news effect
    bdays = pd.bdate_range(pd.Timestamp(start) - pd.Timedelta(days=200), end)
    inst = {"WHEAT": ["wheat", "barley"], "CORN": ["corn"], "RAPESEED": ["rapeseed", "sunflower"]}
    level = {"WHEAT": 250.0, "CORN": 220.0, "RAPESEED": 480.0}
    price_rows = []
    for name, comms in inst.items():
        shock = pd.Series(0.0, index=bdays)
        for _, e in ev[ev["comm"].isin(comms) | ((name == "WHEAT") & (ev["intensity"] == 3) & ev["headline"].notna())].iterrows():
            pos = bdays.searchsorted(e["date"])
            size = e["dir"] * e["intensity"] * effect_size
            # Planted effect profile (positive control): 20% on the event day and 80% as a
            # delayed reaction over trading days +3..+8, i.e. information that is in the news
            # but not yet in prices when the news is published.
            prof = [(0, 0.2)] + [(k, 0.8 / 6) for k in range(3, 9)]
            for k, wgt in prof:
                if 0 <= pos + k < len(bdays):
                    shock.iloc[pos + k] += size * wgt
        noise = rng.normal(0, 0.013, len(bdays))
        lp = np.log(level[name]) + np.cumsum(noise + shock.values - 0.00002)
        price_rows.append(pd.DataFrame({"date": bdays.date, "close": np.exp(lp).round(2), "instrument": name}))
    prices = pd.concat(price_rows)
    prices.to_csv(SAMPLE_DIR / "demo_prices.csv", index=False)

    # --- articles
    recs = []
    for _, e in ev.iterrows():
        cov = 0
        wire_text = None
        for s, (vol, relr, spec, lag, orig, noise) in SOURCES.items():
            p_cover = min(0.95, vol / 30 * (1.5 if e["intensity"] >= 2 else 1.0) * 3)
            if rng.random() > p_cover * relr:
                continue
            d = e["dir"] if rng.random() > noise else -e["dir"]
            country = rng.choice(["Romania", "Romania", "Ukraine", "Russia", "Bulgaria"])
            if wire_text is not None and rng.random() > orig:
                body = wire_text + " " + rng.choice(["", "The report was republished.", "(Republished)"])
                title = wire_title
            else:
                body = _text(e["cat"], d, e["comm"], country, rng, e["intensity"])
                if spec < 0.5:
                    body = body.split(". ")[0] + "."
                title = e["headline"] if isinstance(e["headline"], str) else f"{country} {e['comm']}: {body.split('.')[0][:90]}"
                if wire_text is None:
                    wire_text, wire_title = body, title
            pub = e["date"] + pd.Timedelta(days=int(lag + rng.integers(0, 2)))
            if pub > pd.Timestamp(end):
                continue
            recs.append({"publication": s, "date": pub, "title": title, "body": body})
            cov += 1
    for day in days:
        for s, (vol, relr, *_r) in SOURCES.items():
            if rng.random() < vol / 30 * (1 - relr) * 0.8:
                t = rng.choice(IRRELEVANT)
                recs.append({"publication": s, "date": day, "title": t[:80], "body": t})
    arts = pd.DataFrame(recs).sort_values("date").reset_index(drop=True)

    # --- write as ProQuest "Text only" exports, one file per year
    files = []
    for yr, g in arts.groupby(arts["date"].dt.year):
        lines = ["Report Information from ProQuest", f"Synthetic demonstration export {yr}", "_" * 60, ""]
        for i, r in enumerate(g.itertuples(), 1):
            lines += [f"Document {i} of {len(g)}", "", r.title, "",
                      "Author: Staff", f"Publication info: {r.publication}; {r.date:%d %b %Y}.", "",
                      f"Full text: {r.body}", "",
                      "Subject: Grain; Agriculture", f"Title: {r.title}",
                      f"Publication title: {r.publication}",
                      f"Publication date: {r.date:%b %d, %Y}", "Source type: Wire Feeds",
                      "Language of publication: English", f"ProQuest document ID: DEMO{yr}{i:05d}",
                      "Copyright: Synthetic data for demonstration.", "", "_" * 60, ""]
        p = SAMPLE_DIR / f"demo_proquest_export_{yr}.txt"
        p.write_text("\n".join(lines))
        files.append(p)
    return {"files": files, "prices": SAMPLE_DIR / "demo_prices.csv", "n_articles": len(arts),
            "n_events": len(ev)}
