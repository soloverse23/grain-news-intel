"""Input channel B: topic-driven crawling of open news sources.

1. A topic prompt is turned into search queries (Claude if available, else the
   prompt itself plus lexicon combinations).
2. Candidate articles are discovered via the GDELT DOC 2.0 API (open news
   index, rolling ~3-month window) and optional RSS feeds.
3. Article text is fetched only where robots.txt allows it; paywalled or
   blocked pages keep title + snippet and are flagged.
"""
from __future__ import annotations

import time
import urllib.robotparser
from datetime import datetime, timedelta, timezone
from urllib.parse import quote, urlparse

import pandas as pd
import requests

from . import llm
from .config import RELEVANCE_EFFORT, RELEVANCE_MODEL, USER_AGENT
from .ingest import _finish

GDELT = "https://api.gdeltproject.org/api/v2/doc/doc"

QUERY_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"], "additionalProperties": False,
}


def expand_topic(topic: str, n: int = 5) -> list[str]:
    if llm.available():
        sys = ("You write short keyword queries for a news search engine (GDELT DOC API). "
               "Use 2-5 English keywords per query; use quoted phrases for multi-word names; "
               "use OR inside parentheses when useful. No site: operators.")
        r = llm.json_call(sys, f"Topic: {topic}\nReturn {n} diverse queries.",
                          QUERY_SCHEMA, RELEVANCE_MODEL, RELEVANCE_EFFORT, 1000)
        q = [s for s in r.get("queries", []) if s.strip()]
        if q:
            return q[:n]
    base = topic.strip()
    return [base, f"{base} Romania", f"{base} Black Sea grain"][:n]


def gdelt_search(query: str, days: int = 90, maxrecords: int = 100) -> list[dict]:
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=min(days, 90))
    url = (f"{GDELT}?query={quote(query + ' sourcelang:english')}&mode=artlist&format=json"
           f"&maxrecords={maxrecords}&sort=datedesc"
           f"&startdatetime={start:%Y%m%d%H%M%S}&enddatetime={end:%Y%m%d%H%M%S}")
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    try:
        arts = r.json().get("articles", [])
    except ValueError:
        return []  # GDELT returns plain text for rate limits / bad queries
    return [{"title": a.get("title", ""), "url": a.get("url", ""),
             "publication": a.get("domain", ""), "date": a.get("seendate", "")[:8],
             "language": a.get("language", "")} for a in arts]


def rss_search(feed_url: str) -> list[dict]:
    import feedparser
    f = feedparser.parse(feed_url, agent=USER_AGENT)
    pub = f.feed.get("title", urlparse(feed_url).netloc)
    return [{"title": e.get("title", ""), "url": e.get("link", ""), "publication": pub,
             "date": e.get("published", e.get("updated", "")), "body": e.get("summary", "")}
            for e in f.entries]


_robots: dict[str, urllib.robotparser.RobotFileParser] = {}


def allowed(url: str) -> bool:
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            txt = requests.get(base + "/robots.txt", headers={"User-Agent": USER_AGENT}, timeout=10).text
            rp.parse(txt.splitlines())
        except Exception:
            rp.parse([])
        _robots[base] = rp
    return _robots[base].can_fetch(USER_AGENT, url)


def fetch_text(url: str) -> tuple[str, str]:
    """Return (text, status). status in {ok, robots_disallow, short, error}."""
    import trafilatura
    if not allowed(url):
        return "", "robots_disallow"
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
        text = trafilatura.extract(r.text, include_comments=False) or ""
    except Exception:
        return "", "error"
    return text, ("ok" if len(text) > 400 else "short")


def crawl(topic: str, days: int = 90, per_query: int = 75, feeds: list[str] | None = None,
          fetch: bool = True, progress=None) -> tuple[pd.DataFrame, dict]:
    queries = expand_topic(topic)
    found: list[dict] = []
    for i, q in enumerate(queries):
        found += gdelt_search(q, days, per_query)
        if progress:
            progress(f"query {i + 1}/{len(queries)}: {q}")
        time.sleep(5.5)  # GDELT rate limit: one request per 5 s
    for f in feeds or []:
        try:
            found += rss_search(f)
        except Exception:
            pass
    seen, uniq = set(), []
    for a in found:
        if a["url"] and a["url"] not in seen:
            seen.add(a["url"]); uniq.append(a)
    status = {}
    if fetch:
        for i, a in enumerate(uniq):
            text, st = fetch_text(a["url"])
            status[st] = status.get(st, 0) + 1
            a["body"] = text or a.get("body", "") or a["title"]
            a["fetch_status"] = st
            if progress and i % 10 == 0:
                progress(f"fetched {i + 1}/{len(uniq)}")
            time.sleep(0.5)
    df = _finish(uniq, "crawl", f"crawl: {topic}")
    meta = {"topic": topic, "queries": queries, "candidates": len(found), "unique": len(uniq),
            "fetch_status": status}
    return df, meta
