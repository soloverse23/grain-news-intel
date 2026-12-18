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
  python -m gi.backfill daily 2017-01-01 2026-12-16     (volume + tone per day and query)
  python -m gi.backfill promote_meta                   (headline-level corpus, no page fetch)
  python -m gi.backfill promote                        (full-text corpus, after fetch)
  python -m gi.backfill coverage
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
import urllib.robotparser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
import urllib3

from . import store
from .config import USER_AGENT, WORKSPACE
from .ingest import _finish

GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_DELAY = 8.0          # GDELT allows one request per 5 s; keep a margin
GDELT_DEADLINE = 120       # hard cap (s) on one GDELT response, see _gdelt
SLICE_TARGET = 200         # expected articles per discovery slice (API cap 250)
DOMAIN_DELAY = 2.0         # seconds between two requests to the same domain
MAX_BYTES = 3_000_000
MIN_CHARS = 400

QUERIES = {
    "romania_grain": "(wheat OR maize OR corn OR grain OR barley OR rapeseed OR sunflower) "
                     "(Romania OR Romanian OR Constanta) sourcelang:english",
    "romanian_sources": "(wheat OR maize OR corn OR grain OR cereals OR barley OR rapeseed) "
                        "sourcecountry:romania sourcelang:romanian",
    "black_sea_routes": '(grain OR wheat OR corn) ("grain corridor" OR "Black Sea corridor" '
                        'OR "Danube ports" OR "Constanta port") sourcelang:english',
    "reuters": '(wheat OR maize OR corn OR grain OR barley OR rapeseed OR sunflower) '
               '(Romania OR Romanian OR Constanta OR "Black Sea") domain:reuters.com',
}

# Readable names for domains whose publisher is known (others keep the domain).
DOMAIN_NAMES = {"reuters.com": "Reuters", "bloomberg.com": "Bloomberg", "ft.com": "Financial Times",
                "agerpres.ro": "Agerpres", "euractiv.com": "Euractiv", "theguardian.com": "The Guardian",
                "agroinfo.ro": "Agroinfo", "agrointel.ro": "Agrointel", "zf.ro": "Ziarul Financiar",
                "economica.net": "Economica.net", "profit.ro": "Profit.ro", "world-grain.com": "World Grain",
                "hotnews.ro": "HotNews", "digi24.ro": "Digi24", "romania-insider.com": "Romania Insider",
                "spglobal.com": "S&P Global", "apnews.com": "Associated Press", "ukragroconsult.com": "UkrAgroConsult",
                "latifundist.com": "Latifundist", "agrimoney.com": "Agrimoney", "farmdoc.illinois.edu": "farmdoc"}
_SYND = re.compile(r"\((?:Reuters|REUTERS)\)|\bReuters\b")

STATUS = WORKSPACE / "discovery_status.txt"
LOG = WORKSPACE / "discovery.log"

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"})


def _id(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:16]


# ------------------------------------------------------------------ GDELT discovery
_last_call = [0.0]
_cooldown = [0.0]          # current throttle pause (s); 0 while GDELT answers normally
COOLDOWN_MIN, COOLDOWN_MAX = 120, 1800


def _throttled() -> None:
    """GDELT refused us (429 / 'limit requests'). Stop all requests for a pause that doubles on
    every refusal (2 -> 4 -> 8 -> 16 -> 30 min). Retrying every few seconds keeps the IP flagged."""
    _cooldown[0] = min(max(_cooldown[0] * 2, COOLDOWN_MIN), COOLDOWN_MAX)
    print(f"{time.strftime('%H:%M:%S')} GDELT throttled: pausing {_cooldown[0] / 60:.0f} min",
          file=sys.stderr, flush=True)
    time.sleep(_cooldown[0])


def _gdelt(params: dict) -> dict | None:
    for attempt in range(8):
        wait = GDELT_DELAY - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            # The requests timeout is per socket read; a server that trickles bytes can hold a
            # call open for hours. Read the body under a hard overall deadline instead.
            r = _session.get(GDELT, params={**params, "format": "json"}, timeout=(15, 60), stream=True)
            body, t0 = bytearray(), time.time()
            for chunk in r.iter_content(65536):
                body += chunk
                if time.time() - t0 > GDELT_DEADLINE:
                    r.close()
                    raise requests.Timeout("GDELT response exceeded the overall deadline")
            text = body.decode(r.encoding or "utf-8", errors="replace")
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 429 or "limit requests" in text[:200]:
            _throttled()
            continue
        if _cooldown[0]:
            print(f"{time.strftime('%H:%M:%S')} GDELT answering again", file=sys.stderr, flush=True)
            _cooldown[0] = 0.0
        try:
            return json.loads(text)
        except ValueError:
            return {}  # GDELT answers malformed or empty queries with plain text
    return None


def _ts(d: datetime) -> str:
    return d.strftime("%Y%m%d%H%M%S")


def daily_volume(query: str, start: str, end: str) -> pd.Series:
    """Articles per day matching `query` (GDELT volume timeline), one request per year.
    Days of a year whose request failed are NaN (unknown), not zero."""
    out, failed = [], []
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    for y in range(s0.year, e0.year + 1):
        a, b = max(s0, pd.Timestamp(f"{y}-01-01")), min(e0, pd.Timestamp(f"{y + 1}-01-01"))
        if a >= b:
            continue
        j = _gdelt({"query": query, "mode": "timelinevolraw", "timelinesmooth": 0,
                    "startdatetime": _ts(a), "enddatetime": _ts(b)})
        if j is None:
            failed.append((a, b))
            continue
        for x in (j.get("timeline") or [{}])[0].get("data", []):
            out.append((pd.Timestamp(x["date"][:8]), x["value"]))
    s = pd.DataFrame(out, columns=["d", "n"]).groupby("d")["n"].sum() if out else pd.Series(dtype=float)
    for a, b in failed:
        days = pd.date_range(a, b - pd.Timedelta(days=1), freq="D")
        s = pd.concat([s, pd.Series(np.nan, index=days)])
    return s.sort_index()


def tone_timeline(query: str, start: str, end: str) -> pd.Series:
    """Average GDELT tone per day for articles matching `query` (one request per year)."""
    out = []
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    for y in range(s0.year, e0.year + 1):
        a, b = max(s0, pd.Timestamp(f"{y}-01-01")), min(e0, pd.Timestamp(f"{y + 1}-01-01"))
        if a >= b:
            continue
        j = _gdelt({"query": query, "mode": "timelinetone", "timelinesmooth": 0,
                    "startdatetime": _ts(a), "enddatetime": _ts(b)}) or {}
        for x in (j.get("timeline") or [{}])[0].get("data", []):
            out.append((pd.Timestamp(x["date"][:8]), x["value"]))
    if not out:
        return pd.Series(dtype=float)
    return pd.DataFrame(out, columns=["d", "v"]).groupby("d")["v"].mean()


def daily_series(start: str, end: str, queries: dict | None = None) -> pd.DataFrame:
    """Store GDELT daily volume and tone per query in table `gdelt_daily` (aggregate data only)."""
    rows = []
    for name, q in (queries or QUERIES).items():
        v, t = daily_volume(q, start, end), tone_timeline(q, start, end)
        df = pd.concat([v.rename("volume"), t.rename("tone")], axis=1).reset_index(names="date")
        df["query"] = name
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df["date"] = df["date"].dt.date.astype(str)
    df["id"] = df["query"] + "|" + df["date"]
    store.upsert(df, "gdelt_daily")
    return df


def plan(start: str, end: str, queries: dict | None = None) -> pd.DataFrame:
    """Cut [start, end] into slices with an expected <= SLICE_TARGET articles each."""
    queries = queries or QUERIES
    have = store.read("crawl_slices")
    rows = []
    for name, q in queries.items():
        days = pd.date_range(start, end, freq="D")
        if len(have):
            h = have[have["query"] == name]
            covered = set()
            for a, b in zip(pd.to_datetime(h["start"]), pd.to_datetime(h["end"])):
                covered.update(pd.date_range(a.normalize(), b - pd.Timedelta(seconds=1), freq="D"))
            days = days[~days.isin(covered)]
        if len(days) == 0:
            continue
        # plan each run of consecutive uncovered days separately
        runs = (pd.Series(days).diff() != pd.Timedelta(days=1)).cumsum()
        for _, run in pd.Series(days).groupby(runs.values):
            rows += _plan_run(name, q, run.iloc[0], run.iloc[-1])
    if not rows:
        return have
    p = pd.DataFrame(rows, columns=["query", "start", "end", "expected"])
    p["start"] = p["start"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    p["end"] = p["end"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    p["id"] = p["query"] + "|" + p["start"] + "|" + p["end"]
    p["n"], p["done"] = -1, False
    store.upsert(p, "crawl_slices")
    return store.read("crawl_slices")


def _plan_run(name: str, q: str, first: pd.Timestamp, last: pd.Timestamp) -> list:
    """Slices of <= SLICE_TARGET expected articles over consecutive days. Days whose volume is
    unknown (failed request) are left unplanned, so the next plan() call retries them."""
    days = pd.date_range(first.date().isoformat(), last.date().isoformat(), freq="D")
    vol = daily_volume(q, str(days[0].date()), str(days[-1].date()))
    vol = vol[~vol.index.duplicated()].reindex(days)
    known = vol.notna()
    # GDELT omits days without articles: inside a successful year a missing day means 0
    vol = vol.where(~(vol.isna() & _year_ok(vol)), 0.0)
    known = vol.notna()
    rows = []
    for _, run in vol[known].groupby((~known).cumsum()[known]):
        acc, s = 0, None
        for d, n in run.items():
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
            rows.append((name, s, run.index[-1] + pd.Timedelta(days=1), acc))
    return rows


def _year_ok(vol: pd.Series) -> pd.Series:
    """True for days in a calendar year for which the volume request returned data."""
    ok_years = set(vol.dropna().index.year)
    return pd.Series(vol.index.year.isin(ok_years), index=vol.index)


def replan_suspicious(max_days: int = 45) -> pd.DataFrame:
    """Repair slices planned from a failed volume request: pending slices that span more than
    `max_days` while expecting fewer than SLICE_TARGET articles are removed and their days
    planned again with a fresh volume timeline. Run when no discovery job is running."""
    sl = store.read("crawl_slices")
    if sl.empty:
        return sl
    span = (pd.to_datetime(sl["end"]) - pd.to_datetime(sl["start"])).dt.days
    bad = sl[(~sl["done"].astype(bool)) & (span > max_days) & (sl["expected"] < SLICE_TARGET)]
    if bad.empty:
        return bad
    with store.session():
        store.con().execute("DELETE FROM crawl_slices WHERE id IN (SELECT unnest(?))", [bad["id"].tolist()])
    for q in bad["query"].unique():
        b = bad[bad["query"] == q]
        plan(str(pd.to_datetime(b["start"]).min().date()),
             str((pd.to_datetime(b["end"]).max() - pd.Timedelta(days=1)).date()), {q: QUERIES[q]})
    return bad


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
            if r.status_code == 429:  # throttled: back off once, then leave it for a later pass
                if attempt == 0:
                    ra = r.headers.get("Retry-After", "")
                    time.sleep(min(int(ra), 60) if ra.isdigit() else 20)
                    continue
                out["status"] = "rate_limited"
                return out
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
            html = r.raw.read(MAX_BYTES, decode_content=True)  # bytes: trafilatura detects the charset
            break
        except (requests.RequestException, urllib3.exceptions.HTTPError, OSError):
            # urllib3 errors raised while reading the body are not RequestExceptions
            time.sleep(3)
    else:
        return out
    try:
        doc = trafilatura.bare_extraction(html, url=url, with_metadata=True, include_comments=False,
                                          include_tables=False, favor_precision=True)
    except Exception:  # noqa: BLE001  malformed page
        doc = None
    if doc is None:
        out["status"] = "no_text"
        return out
    d = doc.as_dict() if hasattr(doc, "as_dict") else dict(doc)
    text = d.get("text") or ""
    out.update(title=d.get("title") or "", date=d.get("date") or "", text=text,
               language=detect_language(text))
    out["status"] = "ok" if len(text) >= MIN_CHARS else "short_or_paywall"
    if out["status"] == "ok" and _is_junk(text):
        out["status"] = "consent_or_bot_page"
    return out


def _is_junk(text: str) -> bool:
    """Cookie wall, consent notice or bot check returned instead of the article."""
    from .config import LEX_JUNK_PAGE, count_terms, fold
    return count_terms(" ".join(fold(text).split()[:400]), LEX_JUNK_PAGE) > 0


def fetch(max_urls: int | None = None, workers: int = 64, batch: int = 2000, progress=None,
          stop: threading.Event | None = None, where: str | None = None,
          flush_every: float = 60.0) -> dict:
    """Fetch frontier URLs with status 'new'. Every domain has its own sequential queue (requests
    spaced by DOMAIN_DELAY) and all domains run at once, so a slow site never holds up the others.
    Results are saved every `flush_every` seconds (or `batch` rows), so a crash loses at most that
    much work. Biggest domains start first. Resumable."""
    cond = "status = 'new'" + (f" AND ({where})" if where else "")
    todo = store.query(f"SELECT id, url, domain, title, seendate FROM frontier WHERE {cond} "
                       f"ORDER BY hash(id)" + (f" LIMIT {int(max_urls)}" if max_urls else ""))
    stats, done_total = defaultdict(int), 0
    if todo.empty:
        return {"fetched": 0, "status": {}}
    groups = sorted((g for _, g in todo.groupby("domain")), key=len, reverse=True)
    buf, lock = [], threading.Lock()

    def run_domain(g):
        for i, r in enumerate(g.itertuples()):
            if stop is not None and stop.is_set():
                break
            if i:
                time.sleep(DOMAIN_DELAY)
            try:
                x = _fetch_one(r.url)
            except Exception as e:  # noqa: BLE001  one bad link must not end the whole pass
                x = {"url": r.url, "status": "error", "http": 0, "title": "", "date": "",
                     "text": "", "language": ""}
                print(f"fetch error {type(e).__name__}: {r.url}", file=sys.stderr, flush=True)
            x.update(id=r.id, domain=r.domain, gdelt_title=r.title, seendate=r.seendate)
            with lock:
                buf.append(x)

    def flush():
        nonlocal done_total
        with lock:
            rows = buf[:]
            buf.clear()
        if not rows:
            return
        df = pd.DataFrame(rows)
        df["fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        store.upsert(df, "crawl_text")
        with store.session() as c:
            c.register("_u", df[["id", "status"]])
            c.execute("UPDATE frontier SET status = _u.status FROM _u WHERE frontier.id = _u.id")
            c.unregister("_u")
        for st, n in df["status"].value_counts().items():
            stats[st] += int(n)
        done_total += len(df)
        if progress:
            progress(done_total, dict(stats))

    with ThreadPoolExecutor(max(1, min(workers, len(groups)))) as ex:
        futs = [ex.submit(run_domain, g) for g in groups]
        last = time.time()
        while not all(f.done() for f in futs):
            time.sleep(2)
            if time.time() - last >= flush_every or len(buf) >= batch:
                flush()
                last = time.time()
        for f in futs:          # surface unexpected worker errors after saving what we have
            if f.exception():
                print(f"domain worker failed: {f.exception()!r}", file=sys.stderr, flush=True)
    flush()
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
    t = t[~t["text"].map(_is_junk)]      # pages fetched before the junk check existed
    recs = [{"title": (r["gdelt_title"] or r["title"] or "").strip(), "body": r["text"],
             "publication": publisher(r["domain"]), "date": _date(r), "url": r["url"],
             "language": r["language"], "doc_id": r["id"], "source_type": "web news"}
            for r in t.to_dict("records")]
    df = _finish(recs, "crawl", "GDELT backfill")
    # the full text replaces the headline-only row of the same link (same doc_id = frontier id)
    if store.exists("articles"):
        with store.session():
            store.con().execute("DELETE FROM articles WHERE channel = 'gdelt_meta' AND doc_id IN "
                                "(SELECT unnest(?))", [df["doc_id"].tolist()])
    return store.upsert(df, "articles")


def publisher(domain: str) -> str:
    d = (domain or "").lower().removeprefix("www.")
    for k, v in DOMAIN_NAMES.items():
        if d == k or d.endswith("." + k):
            return v
    return d


def promote_metadata(languages: tuple[str, ...] = ("English", "Romanian")) -> int:
    """Link-level corpus: every discovered item becomes an article whose text is its headline.
    Links whose full text was promoted keep the full-text row (matched by doc_id, the frontier
    id); promote() likewise deletes the headline row it replaces. Idempotent."""
    f = store.query("SELECT id, url, domain, title, seendate, language, sourcecountry, query FROM frontier")
    if f.empty:
        return 0
    f = f[f["language"].isin(languages) & f["title"].fillna("").str.len().gt(15)]
    f = f[~f["query"].fillna("").str.contains(":")]   # site crawlers (wp:/sitemap:) enter with full text only
    if store.exists("articles"):  # links already in the corpus with full text keep it
        full = store.query("SELECT doc_id FROM articles WHERE channel = 'crawl'")
        f = f[~f["id"].isin(set(full["doc_id"]))]
    pubs = f["domain"].map(publisher)
    synd = f["title"].fillna("").str.contains(_SYND) & ~pubs.eq("Reuters")
    recs = [{"title": t, "body": t, "publication": p, "date": str(s)[:8], "url": u,
             "language": l.lower(), "doc_id": i, "source_type": "headline (GDELT)",
             "agency": "Reuters" if (p == "Reuters" or sy) else ""}
            for t, p, s, u, l, i, sy in zip(f["title"], pubs, f["seendate"], f["url"], f["language"],
                                             f["id"], synd)]
    df = _finish(recs, "gdelt_meta", "GDELT link-level")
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
    elif cmd == "job":  # discovery + daily tone/volume + headline corpus, for the UI
        STATUS.write_text("running: discovery")
        try:
            r = discover(argv[2], argv[3], progress=lambda i, n, u: (
                log(f"slice {i}/{n}, new urls {u}"), STATUS.write_text(f"running: discovery {i}/{n} slices"))[0])
            STATUS.write_text("running: daily tone and volume")
            daily_series(argv[2], argv[3])
            r["headline_articles"] = promote_metadata()
            STATUS.write_text(f"done: {r}")
        except Exception as e:  # noqa: BLE001
            STATUS.write_text(f"failed: {e}")
            raise
    elif cmd == "promote_meta":
        r = promote_metadata()
    elif cmd == "daily":
        r = len(daily_series(argv[2], argv[3]))
    else:
        r = coverage()
        for k, v in r.items():
            print(f"\n== {k}\n{v.to_string() if hasattr(v, 'to_string') else v}")
        return
    log(r)


def start_job(start: str, end: str) -> None:
    """Launch discovery in a background process (survives page reloads)."""
    import subprocess
    STATUS.write_text("starting")
    with open(LOG, "a") as fh:
        subprocess.Popen([sys.executable, "-m", "gi.backfill", "job", start, end], stdout=fh, stderr=fh,
                         cwd=str(WORKSPACE.parent), start_new_session=True)


def job_status() -> str:
    return STATUS.read_text() if STATUS.exists() else ""


if __name__ == "__main__":
    _cli(sys.argv)
