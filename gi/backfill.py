"""Automated historical corpus: discovery -> URL frontier -> polite full-text fetch -> articles.

Discovery uses the GDELT DOC 2.0 API (open news index, 2017 onward). The API returns at
most 250 URLs per request, so the time range is first sized with the volume timeline
(one request per query and year) and then cut into slices expected to hold <= 200
articles; a slice that still hits the cap is split in half. All state lives in the
knowledge store, so every stage resumes where it stopped:

  crawl_slices  (query, start, end, n, done)        planned / completed discovery slices
  frontier      (id, url, domain, title, seendate, language, sourcecountry, query, status)
  crawl_text    (id, url, domain, status, http, title, date, language, text, fetched_at)

Fetching respects robots.txt, waits >= DOMAIN_DELAY s between requests to one domain,
never sends credentials or cookies, and keeps only pages with readable public text.
Article text stays in the workspace (outside version control).

CLI (runs in the background, resumable):
  python -m gi.backfill discover 2023-07-01 2023-09-30
  python -m gi.backfill fetch [max_urls]
  python -m gi.backfill promote
  python -m gi.backfill coverage
"""
from __future__ import annotations

import hashlib
import re
import sys
import threading
import time
import urllib.robotparser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import pandas as pd
import requests

from . import store
from .config import USER_AGENT
from .ingest import _finish

GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_DELAY = 5.5          # GDELT allows one request per 5 s
SLICE_TARGET = 200         # expected articles per discovery slice (API cap 250)
DOMAIN_DELAY = 2.0         # seconds between two requests to the same domain
MAX_BYTES = 3_000_000
MIN_CHARS = 400

QUERIES = {
    "romania_grain": "(wheat OR maize OR corn OR grain OR barley OR rapeseed OR sunflower) "
                     "(Romania OR Romanian OR Constanta)",
    "romanian_sources": "(wheat OR maize OR corn OR grain OR cereals OR barley OR rapeseed) "
                        "sourcecountry:romania",
    "black_sea_routes": '(grain OR wheat OR corn) ("grain corridor" OR "Black Sea corridor" '
                        'OR "Danube ports" OR "Constanta port")',
}

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"})


def _id(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:16]


# ------------------------------------------------------------------ GDELT discovery
_last_call = [0.0]


def _gdelt(params: dict) -> dict | None:
    for attempt in range(4):
        wait = GDELT_DELAY - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            r = _session.get(GDELT, params={**params, "format": "json"}, timeout=60)
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 429 or "limit requests" in r.text[:200]:
            time.sleep(15 * (attempt + 1))
            continue
        try:
            return r.json()
        except ValueError:
            return {}  # GDELT answers malformed or empty queries with plain text
    return None


def _ts(d: datetime) -> str:
    return d.strftime("%Y%m%d%H%M%S")


def daily_volume(query: str, start: str, end: str) -> pd.Series:
    """Articles per day matching `query` (GDELT volume timeline), one request per year."""
    out = []
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    for y in range(s0.year, e0.year + 1):
        a, b = max(s0, pd.Timestamp(f"{y}-01-01")), min(e0, pd.Timestamp(f"{y + 1}-01-01"))
        if a >= b:
            continue
        j = _gdelt({"query": query, "mode": "timelinevolraw", "timelinesmooth": 0,
                    "startdatetime": _ts(a), "enddatetime": _ts(b)}) or {}
        for x in (j.get("timeline") or [{}])[0].get("data", []):
            out.append((pd.Timestamp(x["date"][:8]), x["value"]))
    if not out:
        return pd.Series(dtype=float)
    return pd.DataFrame(out, columns=["d", "n"]).groupby("d")["n"].sum()


def plan(start: str, end: str, queries: dict | None = None) -> pd.DataFrame:
    """Cut [start, end] into slices with an expected <= SLICE_TARGET articles each."""
    queries = queries or QUERIES
    have = store.read("crawl_slices")
    rows = []
    for name, q in queries.items():
        if len(have) and ((have["query"] == name) & (have["start"] >= start) &
                          (have["end"] <= end + "T23:59:59")).any():
            continue
        vol = daily_volume(q, start, end)
        days = pd.date_range(start, end, freq="D")
        vol = vol.reindex(days, fill_value=0)
        acc, s = 0, None
        for d, n in vol.items():
            if s is not None and acc + n > SLICE_TARGET:
                rows.append((name, s, d, acc))
                s, acc = None, 0
            if s is None:
                s = d
            acc += n
            if n > SLICE_TARGET:  # a single busy day: split into 6-hour slices
                for h in range(0, 24, 6):
                    rows.append((name, d + pd.Timedelta(hours=h), d + pd.Timedelta(hours=h + 6), n / 4))
                s, acc = None, 0
        if s is not None:
            rows.append((name, s, days[-1] + pd.Timedelta(days=1), acc))
    if not rows:
        return have
    p = pd.DataFrame(rows, columns=["query", "start", "end", "expected"])
    p["start"] = p["start"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    p["end"] = p["end"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    p["id"] = p["query"] + "|" + p["start"] + "|" + p["end"]
    p["n"], p["done"] = -1, False
    store.upsert(p, "crawl_slices")
    return store.read("crawl_slices")


def _artlist(query: str, a: pd.Timestamp, b: pd.Timestamp) -> list[dict] | None:
    j = _gdelt({"query": query, "mode": "artlist", "maxrecords": 250, "sort": "datedesc",
                "startdatetime": _ts(a), "enddatetime": _ts(b)})
    if j is None:
        return None
    return j.get("articles", []) or []


def discover(start: str, end: str, queries: dict | None = None, progress=None,
             stop: threading.Event | None = None) -> dict:
    """Resumable: runs every planned slice that is not yet done."""
    queries = queries or QUERIES
    plan(start, end, queries)
    sl = store.read("crawl_slices", where=f"NOT done AND start >= '{start}' AND start <= '{end}T23:59:59'")
    sl = sl[sl["query"].isin(list(queries))].sort_values("start")
    new_urls = 0
    for i, r in enumerate(sl.itertuples()):
        if stop is not None and stop.is_set():
            break
        stack, found = [(pd.Timestamp(r.start), pd.Timestamp(r.end))], []
        failed = False
        while stack:
            a, b = stack.pop()
            arts = _artlist(queries[r.query], a, b)
            if arts is None:
                failed = True
                break
            if len(arts) >= 250 and (b - a) > pd.Timedelta(hours=1):
                mid = a + (b - a) / 2
                stack += [(a, mid), (mid, b)]
                continue
            found += arts
        if failed:
            continue
        if found:
            f = pd.DataFrame([{"url": x.get("url", ""), "title": x.get("title", ""),
                               "domain": x.get("domain", ""), "seendate": x.get("seendate", ""),
                               "language": x.get("language", ""), "sourcecountry": x.get("sourcecountry", ""),
                               "query": r.query} for x in found if x.get("url")])
            f = f.drop_duplicates("url")
            f["id"] = f["url"].map(_id)
            known = store.query("SELECT id FROM frontier WHERE id IN (SELECT unnest(?))",
                                [f["id"].tolist()]) if store.count("frontier") else pd.DataFrame(columns=["id"])
            f = f[~f["id"].isin(set(known["id"]))]
            f["status"] = "new"
            new_urls += store.upsert(f, "frontier")
        store.query("UPDATE crawl_slices SET done = TRUE, n = ? WHERE id = ?", [len(found), r.id])
        if progress:
            progress(i + 1, len(sl), new_urls)
    return {"slices": len(sl), "new_urls": new_urls, "frontier": store.count("frontier")}


# ------------------------------------------------------------------ full-text fetch
_robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
_robots_lock = threading.Lock()


def _allowed(url: str) -> bool:
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    with _robots_lock:
        if base not in _robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = _session.get(base + "/robots.txt", timeout=10)
                if r.status_code in (401, 403):
                    rp = None  # robots.txt itself is blocked: treat the site as disallowed
                elif r.status_code >= 400:
                    rp.parse([])
                else:
                    rp.parse(r.text.splitlines())
            except requests.RequestException:
                rp.parse([])
            _robots[base] = rp
        rp = _robots[base]
    return rp is not None and rp.can_fetch(USER_AGENT, url)


_RO = set("și în la cu pe din pentru care este mai fost sunt sau prin după fi ale ai lui unei unui acest".split())
_EN = set("the and of to in is for on that with as by from was were are this it at be has have".split())


def detect_language(text: str) -> str:
    w = re.findall(r"[a-zăâîșşțţ]+", text[:4000].lower())
    if not w:
        return ""
    ro, en = sum(x in _RO for x in w), sum(x in _EN for x in w)
    if max(ro, en) < 5:
        return "other"
    return "romanian" if ro > en else "english"


def _fetch_one(url: str) -> dict:
    import trafilatura
    out = {"url": url, "status": "error", "http": 0, "title": "", "date": "", "text": "", "language": ""}
    if not _allowed(url):
        out["status"] = "robots_disallow"
        return out
    for attempt in range(2):
        try:
            r = _session.get(url, timeout=20, stream=True, allow_redirects=True)
            out["http"] = r.status_code
            if r.status_code in (401, 402, 403):
                out["status"] = "blocked_or_paywall"
                return out
            if r.status_code == 404 or r.status_code == 410:
                out["status"] = "gone"
                return out
            if r.status_code >= 500:
                time.sleep(3)
                continue
            if "html" not in r.headers.get("Content-Type", "html"):
                out["status"] = "not_html"
                return out
            raw = r.raw.read(MAX_BYTES, decode_content=True)
            html = raw.decode(r.encoding or r.apparent_encoding or "utf-8", errors="replace")
            break
        except requests.RequestException:
            time.sleep(3)
    else:
        return out
    doc = trafilatura.bare_extraction(html, url=url, with_metadata=True, include_comments=False,
                                      include_tables=False, favor_precision=True)
    if doc is None:
        out["status"] = "no_text"
        return out
    d = doc.as_dict() if hasattr(doc, "as_dict") else dict(doc)
    text = d.get("text") or ""
    out.update(title=d.get("title") or "", date=d.get("date") or "", text=text,
               language=detect_language(text))
    out["status"] = "ok" if len(text) >= MIN_CHARS else "short_or_paywall"
    return out


def fetch(max_urls: int | None = None, workers: int = 24, batch: int = 2000, progress=None,
          stop: threading.Event | None = None, where: str | None = None) -> dict:
    """Fetch frontier URLs with status 'new'. Domains are processed in parallel; requests
    to one domain are sequential and spaced by DOMAIN_DELAY. Resumable."""
    done_total, stats = 0, defaultdict(int)
    while True:
        if stop is not None and stop.is_set():
            break
        lim = batch if max_urls is None else min(batch, max_urls - done_total)
        if lim <= 0:
            break
        cond = "status = 'new'" + (f" AND ({where})" if where else "")
        todo = store.query(f"SELECT id, url, domain, title, seendate FROM frontier WHERE {cond} "
                           f"ORDER BY hash(id) LIMIT {lim}")
        if todo.empty:
            break
        by_dom = {d: g for d, g in todo.groupby("domain")}

        def run_domain(g):
            res = []
            for i, r in enumerate(g.itertuples()):
                if stop is not None and stop.is_set():
                    break
                if i:
                    time.sleep(DOMAIN_DELAY)
                x = _fetch_one(r.url)
                x.update(id=r.id, domain=r.domain, gdelt_title=r.title, seendate=r.seendate)
                res.append(x)
            return res

        rows = []
        with ThreadPoolExecutor(workers) as ex:
            for fut in as_completed([ex.submit(run_domain, g) for g in by_dom.values()]):
                rows += fut.result()
        if not rows:
            break
        df = pd.DataFrame(rows)
        df["fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        store.upsert(df, "crawl_text")
        upd = df[["id", "status"]]
        with store.session() as c:
            c.register("_u", upd)
            c.execute("UPDATE frontier SET status = _u.status FROM _u WHERE frontier.id = _u.id")
            c.unregister("_u")
        for s, n in df["status"].value_counts().items():
            stats[s] += int(n)
        done_total += len(df)
        if progress:
            progress(done_total, dict(stats))
    return {"fetched": done_total, "status": dict(stats)}


# ------------------------------------------------------------------ promote into the corpus
def _date(row) -> str:
    for v in (row.get("date"), row.get("seendate")):
        if isinstance(v, str) and v:
            t = pd.to_datetime(v[:10] if "-" in v else v[:8], errors="coerce")
            if pd.notna(t):
                return t.date().isoformat()
    return ""


def promote(languages: tuple[str, ...] = ("english", "romanian")) -> int:
    """Copy readable fetched pages into `articles` (channel 'crawl'). Idempotent."""
    t = store.query("SELECT * FROM crawl_text WHERE status = 'ok'")
    if t.empty:
        return 0
    t = t[t["language"].isin(languages)]
    recs = [{"title": (r["title"] or r["gdelt_title"] or "").strip(), "body": r["text"],
             "publication": r["domain"], "date": _date(r), "url": r["url"], "language": r["language"],
             "doc_id": r["id"], "source_type": "web news"} for r in t.to_dict("records")]
    df = _finish(recs, "crawl", "GDELT backfill")
    return store.upsert(df, "articles")


# ------------------------------------------------------------------ coverage report
def coverage() -> dict:
    out = {}
    if store.count("crawl_slices"):
        out["discovery"] = store.query(
            "SELECT query, count(*) AS slices, sum(CASE WHEN done THEN 1 ELSE 0 END) AS done, "
            "sum(CASE WHEN n > 0 THEN n ELSE 0 END) AS urls_returned FROM crawl_slices GROUP BY query")
    if store.count("frontier"):
        out["frontier_by_year"] = store.query(
            "SELECT substr(seendate, 1, 4) AS year, status, count(*) AS n FROM frontier "
            "GROUP BY 1, 2 ORDER BY 1, 2").pivot_table(index="year", columns="status", values="n",
                                                       fill_value=0, aggfunc="sum")
    if store.count("crawl_text"):
        out["fetched_by_year_language"] = store.query(
            "SELECT substr(seendate, 1, 4) AS year, language, count(*) AS n FROM crawl_text "
            "WHERE status = 'ok' GROUP BY 1, 2").pivot_table(index="year", columns="language", values="n",
                                                             fill_value=0, aggfunc="sum")
        out["top_domains"] = store.query(
            "SELECT domain, count(*) AS attempted, sum(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok "
            "FROM crawl_text GROUP BY domain ORDER BY ok DESC LIMIT 40")
        out["failure_reasons"] = store.query(
            "SELECT status, count(*) AS n FROM crawl_text GROUP BY status ORDER BY n DESC")
    if store.count("articles"):
        out["articles_by_year_channel"] = store.query(
            "SELECT substr(date, 1, 4) AS year, channel, count(*) AS n FROM articles GROUP BY 1, 2"
        ).pivot_table(index="year", columns="channel", values="n", fill_value=0, aggfunc="sum")
    return out


def _cli(argv):
    cmd = argv[1] if len(argv) > 1 else "coverage"
    log = lambda *a: print(datetime.now().strftime("%H:%M:%S"), *a, flush=True)  # noqa: E731
    if cmd == "discover":
        r = discover(argv[2], argv[3], progress=lambda i, n, u: log(f"slice {i}/{n}, new urls {u}"))
    elif cmd == "fetch":
        r = fetch(int(argv[2]) if len(argv) > 2 else None, where=argv[3] if len(argv) > 3 else None,
                  progress=lambda n, s: log(f"fetched {n}", s))
    elif cmd == "promote":
        r = promote()
    else:
        r = coverage()
        for k, v in r.items():
            print(f"\n== {k}\n{v.to_string() if hasattr(v, 'to_string') else v}")
        return
    log(r)


if __name__ == "__main__":
    _cli(sys.argv)
