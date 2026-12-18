"""Reuters headline + link list from the Internet Archive's public CDX index (no reuters.com request).

reuters.com's robots.txt forbids automated collection and GDELT is throttling, so this reads only
the Wayback Machine index of archived reuters.com URLs. A modern Reuters URL carries the headline
slug and the publication date (.../romania-wheat-exports-rise-2023-05-12/), so the index alone gives
date, headline and link. No article text is collected.

Steps (resumable, each finished CDX page is saved under workspace/reuters_wayback/pages):
    python -m gi.reuters_wayback pages     # download the index pages, politely, with retries
    python -m gi.reuters_wayback build     # parse + filter -> workspace/reuters_wayback/reuters_links.csv
"""
from __future__ import annotations

import os
import re
import sys
import time

import pandas as pd
import requests

from .backfill import _id
from .config import USER_AGENT, WORKSPACE

CDX = "https://web.archive.org/cdx/search/cdx"
OUT = os.path.join(WORKSPACE, "reuters_wayback")
PAGES = os.path.join(OUT, "pages")
# Sections where Romanian / Black Sea grain stories are filed, most relevant first.
PREFIXES = ["www.reuters.com/markets/commodities/", "www.reuters.com/markets/europe/",
            "www.reuters.com/world/europe/", "www.reuters.com/sustainability/",
            "www.reuters.com/business/", "www.reuters.com/world/"]
START, END = "2022-02-01", "2026-12-31"          # the paper's window: February 2022 - December 2026
DELAY = 4                                        # seconds between index requests

S = requests.Session()
S.headers["User-Agent"] = USER_AGENT


def _get(params: dict, tries: int = 8) -> str | None:
    wait = 20
    for _ in range(tries):
        try:
            r = S.get(CDX, params=params, timeout=180)
            if r.status_code == 200 and "<html" not in r.text[:200].lower():
                return r.text
            reason = r.status_code
        except requests.RequestException as e:
            reason = type(e).__name__
        print(time.strftime("%T"), "retry", reason, "in", wait, "s", flush=True)
        time.sleep(wait)
        wait = min(wait * 2, 600)
    return None


def _fname(prefix: str, page: int) -> str:
    return os.path.join(PAGES, re.sub(r"[^a-z0-9]+", "_", prefix.lower()).strip("_") + f"_{page:05d}.txt")


def pages() -> None:
    os.makedirs(PAGES, exist_ok=True)
    for prefix in PREFIXES:
        n = _get({"url": prefix, "matchType": "prefix", "showNumPages": "true"})
        if n is None:
            print(time.strftime("%T"), prefix, "page count unavailable, skipped for now", flush=True)
            continue
        n = int(n.strip())
        print(time.strftime("%T"), prefix, n, "pages", flush=True)
        for p in range(n):
            f = _fname(prefix, p)
            if os.path.exists(f):
                continue
            # world/ contains world/europe/, already covered: its pages are still read, files dedup later
            txt = _get({"url": prefix, "matchType": "prefix", "fl": "timestamp,original,statuscode",
                        "page": p})
            if txt is None:
                print(time.strftime("%T"), prefix, "page", p, "failed, will retry next run", flush=True)
                continue
            with open(f + ".tmp", "w") as fh:
                fh.write(txt)
            os.replace(f + ".tmp", f)
            if p % 10 == 0:
                print(time.strftime("%T"), prefix, "page", p + 1, "/", n, flush=True)
            time.sleep(DELAY)


GRAIN = r"wheat|corn|maize|grain|grains|barley|rapeseed|sunflower|sunoil|cereal|cereals|crop|crops|harvest|" \
        r"oilseed|oilseeds|farmers?|agri\w*|fertili[sz]er|flour|bread|food-exports?|feed"
ROMANIA = r"romania|romanian|romanians|constanta|constanța|danube|galati|sulina|bucharest"
REGION = r"black-sea|ukraine|ukrainian|ukraines|russia|russian|russias|odesa|odessa|izmail|reni|moldova|" \
         r"bulgaria|poland|hungary|slovakia|eu|europe|european|corridor|transit|kyiv|kremlin"
GRAIN_DEAL = r"grain-deal|grain-corridor|grain-initiative|black-sea-grain|grain-export-deal|grain-ships?|grain-ban"


def _words(slug: str) -> set[str]:
    return set(slug.split("-"))


def build() -> pd.DataFrame:
    rows = []
    for f in sorted(os.listdir(PAGES)):
        if not f.endswith(".txt"):
            continue
        for line in open(os.path.join(PAGES, f), encoding="utf-8", errors="replace"):
            parts = line.split()
            if len(parts) < 2:
                continue
            ts, url = parts[0], parts[1]
            url = re.sub(r"[?#].*$", "", url).replace("http://", "https://")
            m = re.search(r"reuters\.com/((?:[a-z0-9-]+/)+)([a-z0-9-]+?)-(20\d\d-\d\d-\d\d)/?$", url)
            if not m:
                continue
            section, slug, date = m.group(1).strip("/"), m.group(2), m.group(3)
            if re.search(r"(^|/)(video|graphics|pictures|podcasts?|live)(/|$)", section):
                continue                         # text articles only
            if not (START <= date <= END):
                continue
            rows.append((date, slug, section, url.rstrip("/") + "/", ts))
    df = pd.DataFrame(rows, columns=["date", "slug", "section", "url", "first_archived"])
    df = df.sort_values("first_archived").drop_duplicates("url").sort_values("date")
    w = df["slug"].map(_words)
    has = lambda rx: w.map(lambda s: any(re.fullmatch(rx, t) for t in s))  # noqa: E731
    g, ro, rg = has(GRAIN), has(ROMANIA), has(REGION)
    deal = df["slug"].str.contains(GRAIN_DEAL)
    df["romania"] = ro
    df["match"] = (ro & (g | rg)).map({True: "romania"}).fillna("")
    df.loc[(df["match"] == "") & (deal | (g & rg)), "match"] = "black_sea_grain"
    df.loc[(df["match"] == "") & ro, "match"] = "romania_other"
    keep = df[df["match"] != ""].copy()
    keep["headline"] = keep["slug"].str.replace("-", " ").str.capitalize()
    keep["doc_id"] = "reuters_wb_" + keep["url"].map(_id)
    keep = keep[["date", "headline", "url", "section", "match", "first_archived", "doc_id"]]
    os.makedirs(OUT, exist_ok=True)
    keep.to_csv(os.path.join(OUT, "reuters_links.csv"), index=False)
    print(f"{len(df):,} dated Reuters URLs in window, {len(keep):,} kept:",
          keep["match"].value_counts().to_dict())
    print(keep.groupby(keep["date"].str[:4]).size().to_dict())
    return keep


if __name__ == "__main__":
    {"pages": pages, "build": build}[sys.argv[1]]()
