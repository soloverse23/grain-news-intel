"""Site-level link discovery that does not depend on GDELT.

Two channels, both public interfaces that sites publish for machines:
  * sitemaps (robots.txt `Sitemap:` lines; indexes are walked, child sitemaps outside the date
    window are skipped by the date in their name or their lastmod),
  * the WordPress REST API (`/wp-json/wp/v2/posts?search=...&after=...&before=...`).
Links whose URL slug or title carries a grain term go into `frontier` (query 'sitemap:<site>' or
'wp:<site>', status 'new'); backfill.fetch() then downloads them like GDELT links (robots.txt,
polite per-domain delay, junk-page check). A link GDELT already found keeps its row.

Sites whose robots.txt blocks AI crawlers (ClaudeBot / anthropic-ai), and reuters.com, are excluded.
Resumable: finished (site, channel) pairs are recorded in `site_runs`.
"""
from __future__ import annotations

import gzip
import re
import sys
import threading
import time
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import requests
import urllib3

from . import store
from .backfill import _id
from .config import USER_AGENT, fold

WINDOW = ("2022-02-01", "2026-12-17")   # paper: February 2022 to December 2026
SITE_DELAY = 2.0           # seconds between requests to one site
MAX_CHILD_SITEMAPS = 2500  # per site, after date filtering
REQUEST_DEADLINE = 120     # hard cap (s) on one response

# site: (language, sourcecountry, channel, title filter). WordPress search also matches the body,
# so a hit is kept only when its title or slug carries a grain term (on farming sites too).
SITES = {
    # WordPress API: farming sites (search is already on topic) ...
    "agrointel.ro": ("Romanian", "Romania", "wp", True),
    "revista-ferma.ro": ("Romanian", "Romania", "wp", True),
    "agroinfo.ro": ("Romanian", "Romania", "wp", True),
    "agrobiznes.ro": ("Romanian", "Romania", "wp", True),
    # ... general news sites (keep a hit only if its title has a grain term)
    "economica.net": ("Romanian", "Romania", "wp", True),
    "hotnews.ro": ("Romanian", "Romania", "wp", True),
    "financiarul.ro": ("Romanian", "Romania", "wp", True),
    "mediafax.ro": ("Romanian", "Romania", "wp", True),
    "capital.ro": ("Romanian", "Romania", "wp", True),
    "business-review.eu": ("English", "Romania", "wp", True),
    "hellenicshippingnews.com": ("English", "Greece", "wp", True),
    "gcaptain.com": ("English", "United States", "wp", True),
    # sitemaps
    "zf.ro": ("Romanian", "Romania", "sitemap", True),
    "stiriagricole.ro": ("Romanian", "Romania", "sitemap", True),
    "profit.ro": ("Romanian", "Romania", "sitemap", True),
    "digi24.ro": ("Romanian", "Romania", "sitemap", True),
    "ziuaconstanta.ro": ("Romanian", "Romania", "sitemap", True),
    "wall-street.ro": ("Romanian", "Romania", "sitemap", True),
    "news.ro": ("Romanian", "Romania", "sitemap", True),
    "adevarul.ro": ("Romanian", "Romania", "sitemap", True),
    "agerpres.ro": ("Romanian", "Romania", "sitemap", True),
    "rferl.org": ("English", "Czech Republic", "sitemap", True),
    "ukrinform.net": ("English", "Ukraine", "sitemap", True),
    "kyivindependent.com": ("English", "Ukraine", "sitemap", True),
    "latifundist.com": ("English", "Ukraine", "sitemap", True),
    "seenews.com": ("English", "Bulgaria", "sitemap", True),
    "intellinews.com": ("English", "Germany", "sitemap", True),
    "farmpolicynews.illinois.edu": ("English", "United States", "sitemap", True),
    # second wave (2026-12-18): general / regional outlets that allow crawling; a grain term AND a
    # region term (Romania, Ukraine, Black Sea, Danube, Odesa, Constanta, Moldova, corridor) required
    "euronews.com": ("English", "France", "sitemap", True, True),
    "independent.co.uk": ("English", "United Kingdom", "sitemap", True, True),
    "voanews.com": ("English", "United States", "sitemap", True, True),
    "kyivpost.com": ("English", "Ukraine", "wp", True, True),
    "emerging-europe.com": ("English", "United Kingdom", "wp", True, True),
    "agweb.com": ("English", "United States", "sitemap", True, True),
    "nasdaq.com": ("English", "United States", "sitemap", True, True),
    "fwi.co.uk": ("English", "United Kingdom", "sitemap", True, True),
    "dailysabah.com": ("English", "Turkey", "sitemap", True, True),
    "hurriyetdailynews.com": ("English", "Turkey", "sitemap", True, True),
    "moldpres.md": ("Romanian", "Moldova", "sitemap", True, True),
    "newsmaker.md": ("Romanian", "Moldova", "wp", True, True),
}
_REGION = ("roman", "ukrain", "ucrain", "danub", "dunar", "odes", "constant", "moldov", "corridor",
           "coridor", "izmail", "ismail", "bulgar")


def needs_region(host: str) -> bool:
    v = SITES.get(host, ())
    return len(v) > 4 and bool(v[4])


def is_region(text: str) -> bool:
    t = fold(text)
    return "black sea" in t or "marea neagra" in t or any(
        w.startswith(_REGION) for w in re.findall(r"[a-z]+", t))
WP_TERMS = {"Romanian": ["grau", "porumb", "cereale", "recolta", "orz", "rapita", "floarea-soarelui"],
            "English": ["wheat", "grain", "corn", "maize", "barley", "rapeseed", "sunflower"]}

# grain terms in a URL slug or title (folded, word tokens). Romanian: stems; English: exact words.
_RO_STEMS = ("grau", "porumb", "cereal", "rapit", "recolt", "fermier", "agricult", "secet",
             "insamant", "semanat")
_RO_WORDS = {"orz", "orzul", "orzului", "grane"}
_EN_WORDS = {"wheat", "grain", "grains", "corn", "maize", "barley", "rapeseed", "sunflower", "harvest",
             "harvests", "crop", "crops", "farmer", "farmers", "fertiliser", "fertilisers", "fertilizer",
             "fertilizers", "agriculture", "agricultural", "agri", "agrarian", "silos", "drought"}
_SKIP_CHILD = re.compile(r"(?i)(tag|author|categor|page|video|image|static|gallery|foto|topic|keyword|"
                         r"person|rubric-list|sitemap-site)")
_YM = re.compile(r"(?<!\d)(20\d\d)(?:[-_/]?(0[1-9]|1[0-2]))?(?!\d)")
_S = requests.Session()
_S.headers["User-Agent"] = USER_AGENT
_lock = threading.Lock()


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def is_grain(text: str) -> bool:
    toks = re.findall(r"[a-z]+", fold(text).replace("floarea-soarelui", "floareasoarelui"))
    return any(t.startswith(_RO_STEMS) or t in _RO_WORDS or t in _EN_WORDS or t == "floareasoarelui"
               for t in toks)


class _Site:
    """Polite client for one site: robots.txt, fixed delay between requests."""

    def __init__(self, host: str):
        self.host, self.last, self.n, self.delay = host, 0.0, 0, SITE_DELAY
        self.base = f"https://www.{host}" if host.count(".") == 1 else f"https://{host}"
        self.rp = urllib.robotparser.RobotFileParser()
        txt = self.get_text(self.base + "/robots.txt", check=False) or ""
        self.rp.parse(txt.splitlines())
        self.robots_txt = txt
        self.ai_blocked = bool(re.search(r"(?i)user-agent:\s*(ClaudeBot|anthropic-ai|Claude-Web)", txt))

    def get(self, url: str, check: bool = True, **kw) -> requests.Response | None:
        if check and not self.rp.can_fetch(USER_AGENT, url):
            return None
        wait = self.delay - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.time()
        self.n += 1
        for attempt in range(3):
            try:
                # timeout is per socket read; a trickling server could hold a call for hours, so the
                # body is read under a hard overall deadline (same fix as GDELT discovery)
                r = _S.get(url, timeout=(15, 45), stream=True, **kw)
                body, t0 = bytearray(), time.time()
                for chunk in r.iter_content(65536):
                    body += chunk
                    if time.time() - t0 > REQUEST_DEADLINE:
                        r.close()
                        raise requests.Timeout("overall deadline exceeded")
                r._content = bytes(body)
            except (requests.RequestException, urllib3.exceptions.HTTPError, OSError) as e:
                _log(f"{self.host}: {type(e).__name__} on {url[:90]}, retry {attempt + 1}/3")
                time.sleep(10 * (attempt + 1))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                if r.status_code >= 500:
                    _log(f"{self.host}: HTTP {r.status_code}, waiting before retry {attempt + 1}/3")
                # the site asks us to slow down: wait, and keep a doubled gap for the rest of the run
                if r.status_code == 429:
                    self.delay = min(self.delay * 2, 30.0)
                    _log(f"{self.host}: 429, gap now {self.delay:.0f} s")
                ra = r.headers.get("Retry-After", "")
                time.sleep(min(int(ra), 600) if ra.isdigit() else 60 * (attempt + 1))
                continue
            return r
        return None

    def get_text(self, url: str, check: bool = True) -> str | None:
        r = self.get(url, check)
        if r is None or r.status_code != 200:
            return None
        b = r.content
        if url.endswith(".gz") or b[:2] == b"\x1f\x8b":
            try:
                b = gzip.decompress(b)
            except OSError:
                pass
        return b.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ sitemaps
def _in_window_name(url: str) -> bool | None:
    """True/False if the sitemap URL names a year(-month) inside/outside the window; None if not."""
    m = list(_YM.finditer(url.split("://", 1)[-1].split("/", 1)[-1]))
    if not m:
        return None
    y, mo = m[-1].group(1), m[-1].group(2)
    if mo:
        return WINDOW[0][:7] <= f"{y}-{mo}" <= WINDOW[1][:7]
    return WINDOW[0][:4] <= y <= WINDOW[1][:4]


def _entries(xml: str) -> list[dict]:
    out = []
    for block in re.findall(r"<(?:url|sitemap)>(.*?)</(?:url|sitemap)>", xml, flags=re.S):
        g = lambda tag: (re.search(rf"<{tag}>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</{tag}>", block, re.S)  # noqa: E731
                         or [None, ""])[1].strip()
        out.append({"loc": g("loc"), "lastmod": g("lastmod"), "pub": g("news:publication_date"),
                    "title": g("news:title") or g("image:title")})
    return out


def _date(e: dict) -> str:
    for v in (e["pub"], e["lastmod"]):
        if re.match(r"20\d\d-\d\d-\d\d", v or ""):
            return v[:10]
    m = re.search(r"/(20\d\d)[/-](0[1-9]|1[0-2])[/-](0[1-9]|[12]\d|3[01])/", e["loc"])
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""


def sitemap_links(site: _Site) -> list[dict]:
    roots = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", site.robots_txt) or \
        [site.base + "/sitemap.xml", site.base + "/sitemap_index.xml"]
    seen, queue, links, children = set(), list(dict.fromkeys(roots)), [], 0
    while queue and children < MAX_CHILD_SITEMAPS:
        sm = queue.pop(0)
        if sm in seen:
            continue
        seen.add(sm)
        xml = site.get_text(sm)
        if not xml:
            continue
        children += 1
        ents = _entries(xml)
        if "<sitemapindex" in xml[:2000]:
            for e in ents:
                u = e["loc"]
                if not u or _SKIP_CHILD.search(u.rsplit("/", 1)[-1]):
                    continue
                inw = _in_window_name(u)
                lm = (e["lastmod"] or "")[:10]
                if inw is False or (inw is None and lm and lm < WINDOW[0]):
                    continue
                queue.append(u)
            continue
        for e in ents:
            d = _date(e)
            if not e["loc"] or not d or not (WINDOW[0] <= d <= WINDOW[1]):
                continue
            slug = e["loc"].split("://", 1)[-1].split("/", 1)[-1]
            txt = slug.replace("-", " ").replace("_", " ") + " " + e["title"]
            if is_grain(txt) and (not needs_region(site.host) or is_region(txt)):
                links.append({"url": e["loc"], "title": e["title"], "date": d})
        if children % 50 == 0:
            _log(f"{site.host}: {children} sitemaps read, {len(links)} grain links (queue {len(queue)})")
    return links


# ------------------------------------------------------------------ WordPress REST API
def _terms_done(host: str) -> set:
    if not store.exists("site_terms"):
        return set()
    return set(store.query("SELECT term FROM site_terms WHERE site = ?", [host])["term"])


def wp_links(site: _Site, language: str, title_filter: bool, on_term=None) -> list[dict]:
    """WordPress search, one request series per (term, year). Finished terms are recorded in
    `site_terms` (and their links saved through `on_term`), so a restart skips them."""
    api = site.base + "/wp-json/wp/v2/posts"
    links, terms = [], WP_TERMS[language]
    years = list(range(int(WINDOW[0][:4]), int(WINDOW[1][:4]) + 1))
    done = _terms_done(site.host)
    for ti, term in enumerate(terms, 1):
        if term in done:
            _log(f"{site.host}: wp '{term}' done (earlier run) [{ti}/{len(terms)}]")
            continue
        tl = []
        for yi, y in enumerate(years, 1):
            page, pages = 1, 1
            while page <= pages:
                r = site.get(api, params={"search": term, "after": f"{y}-01-01T00:00:00",
                                          "before": f"{y + 1}-01-01T00:00:00", "per_page": 100,
                                          "page": page, "_fields": "date,link,title"})
                if r is None or r.status_code != 200:
                    break
                pages = min(int(r.headers.get("X-WP-TotalPages", 1) or 1), 50)
                try:
                    rows = r.json()
                except ValueError:
                    break
                for x in rows:
                    t = re.sub(r"<[^>]+>", "", (x.get("title") or {}).get("rendered", ""))
                    t = re.sub(r"&#?\w+;", " ", t).strip()
                    if not (x.get("date") or "")[:4].isdigit():
                        continue
                    txt = t + " " + x.get("link", "").replace("-", " ")
                    if title_filter and not is_grain(txt):
                        continue
                    if needs_region(site.host) and not is_region(txt):
                        continue
                    tl.append({"url": x.get("link", ""), "title": t, "date": (x.get("date") or "")[:10]})
                page += 1
            _log(f"{site.host}: wp '{term}' year {y} done ({yi}/{len(years)}) "
                 f"[term {ti}/{len(terms)}], {len(tl)} links in term")
        links += tl
        if on_term:
            on_term(term, tl)
        with _lock:
            store.write(pd.DataFrame([{"site": site.host, "term": term, "links": len(tl)}]), "site_terms",
                        if_exists="append")
        _log(f"{site.host}: wp '{term}' done, {len(links)} links so far [{ti}/{len(terms)}]")
    return links


# ------------------------------------------------------------------ run
def _save(host: str, channel: str, language: str, country: str, links: list[dict]) -> int:
    if not links:
        return 0
    df = pd.DataFrame(links).drop_duplicates("url")
    df = df[df["url"].str.startswith("http") & ~df["url"].str.contains("reuters.com")]
    df["id"] = df["url"].map(_id)
    df["domain"] = df["url"].str.extract(r"https?://(?:www\.)?([^/]+)")[0]
    df["seendate"] = df["date"].str.replace("-", "").str.ljust(8, "0") + "T000000Z"
    df = df.assign(language=language, sourcecountry=country, query=f"{channel}:{host}", status="new")
    df = df[["url", "title", "domain", "seendate", "language", "sourcecountry", "query", "id", "status"]]
    with _lock, store.session():
        known = store.query("SELECT id FROM frontier WHERE id IN (SELECT unnest(?))", [df["id"].tolist()])
        df = df[~df["id"].isin(set(known["id"]))]
        if len(df):
            store.write(df, "frontier", if_exists="append")
    return len(df)


def _done() -> set:
    if not store.exists("site_runs"):
        return set()
    return set(store.query("SELECT site FROM site_runs WHERE done")["site"])


def run_site(host: str) -> dict:
    language, country, channel, tf = SITES[host][:4]
    try:
        site = _Site(host)
    except Exception as e:  # noqa: BLE001
        return {"site": host, "error": type(e).__name__}
    if site.ai_blocked:
        _log(f"{host}: robots.txt blocks AI crawlers, skipped")
        res = {"site": host, "skipped": "ai_blocked", "links": 0, "new": 0}
    else:
        if channel == "wp":   # links are saved term by term, so a restart loses nothing
            saved = [0]

            def on_term(term, tl):
                saved[0] += _save(host, channel, language, country, tl)
            links = wp_links(site, language, tf, on_term)
            res = {"site": host, "channel": channel, "links": len(links), "new": saved[0], "requests": site.n}
        else:
            links = sitemap_links(site)
            res = {"site": host, "channel": channel, "links": len(links),
                   "new": _save(host, channel, language, country, links), "requests": site.n}
    with _lock:
        row = pd.DataFrame([{"site": host, "channel": channel, "links": res.get("links", 0),
                             "new": res.get("new", 0), "done": True,
                             "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}])
        store.write(row, "site_runs", if_exists="append")
    _log(f"{host}: DONE {res}")
    return res


def run(sites: list[str] | None = None, workers: int = 8) -> list[dict]:
    todo = [s for s in (sites or SITES) if s not in _done()]
    _log(f"site discovery: {len(todo)} sites")
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(run_site, todo))


# ------------------------------------------------------------------ fixed source panel for the model
PANEL_MIN_MONTH_SHARE = 0.85   # a panel site must have links in >= 85% of the window's months
PANEL_MAX_GAP_MONTHS = 2       # ... and no run of more than 2 empty months


def panel_ready() -> bool:
    """Every site has finished discovery."""
    return set(SITES) <= _done()


def _site_of(url: pd.Series) -> pd.Series:
    dom = url.fillna("").str.extract(r"https?://(?:www\.)?([^/]+)")[0].fillna("")
    return dom.map(lambda d: next((s for s in SITES if d == s or d.endswith("." + s)), ""))


def _rule(df: pd.DataFrame) -> pd.Series:
    """The site crawlers' selection rule, applied to any link: panel domain, grain term in title or
    URL slug, date in WINDOW."""
    slug = df["url"].fillna("").str.split("/", n=3).str[-1].str.replace(r"[-_/]", " ", regex=True)
    txt = df["title"].fillna("") + " " + slug
    site = _site_of(df["url"])
    ok = txt.map(is_grain) & (~site.map(needs_region) | txt.map(is_region))
    d = df["date"].astype(str).str[:10]
    return (site != "") & ok & d.between(*WINDOW)


def coverage_report(source: str = "frontier") -> pd.DataFrame:
    """Per site: items per month over the window (all discoverers, crawler rule applied), share of
    months with items, longest empty run, weekly coefficient of variation, panel eligibility.
    source='frontier' counts discovered links; source='articles' counts full-text articles in the
    corpus, which is what the model sees (a paywalled site can have links but few texts)."""
    if source == "articles":
        f = store.query("SELECT url, title, date FROM articles WHERE channel = 'crawl'")
        f["date"] = pd.to_datetime(f["date"].astype(str).str[:10], errors="coerce").dt.strftime("%Y-%m-%d")
    else:
        f = store.query("SELECT url, title, seendate FROM frontier WHERE seendate >= ?", [WINDOW[0][:4]])
        f["date"] = pd.to_datetime(f["seendate"].str[:8], format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")
    f = f.dropna(subset=["date"])
    f = f[_rule(f)]
    f["site"] = _site_of(f["url"])
    months = pd.period_range(WINDOW[0], WINDOW[1], freq="M")
    weeks = pd.period_range(WINDOW[0], WINDOW[1], freq="W-FRI")
    rows = []
    for site in SITES:
        g = f[f["site"] == site]
        m = pd.to_datetime(g["date"]).dt.to_period("M").value_counts().reindex(months, fill_value=0)
        w = pd.to_datetime(g["date"]).dt.to_period("W-FRI").value_counts().reindex(weeks, fill_value=0)
        empty = (m == 0).astype(int)
        run = int(empty.groupby((empty != empty.shift()).cumsum()).sum().max()) if len(m) else 0
        share = float((m > 0).mean())
        rows.append({"site": site, "links": len(g), "first": g["date"].min(), "last": g["date"].max(),
                     "month_share": round(share, 2), "max_empty_months": run,
                     "weekly_mean": round(float(w.mean()), 2),
                     "weekly_cv": round(float(w.std() / w.mean()), 2) if w.mean() else None,
                     "panel": bool(share >= PANEL_MIN_MONTH_SHARE and run <= PANEL_MAX_GAP_MONTHS)})
    return pd.DataFrame(rows).sort_values("links", ascending=False)


def panel_sites(source: str = "articles") -> list[str]:
    return coverage_report(source).query("panel")["site"].tolist()


def restrict_to_panel() -> dict:
    """Panel corpus: keep only articles that the site crawlers' own rule selects (domain of an
    eligible panel site, grain term in title or URL slug, date in WINDOW), whoever discovered them.
    Coverage is then the same for every week of the window, so news volume is comparable over
    time. Use with GI_COVERAGE=panel (engine.coverage_mask then treats every period as collected)."""
    sites = set(panel_sites())
    a = store.query("SELECT id, url, title, date FROM articles")
    keep = _rule(a) & _site_of(a["url"]).isin(sites)
    drop = a.loc[~keep, "id"].tolist()
    with store.session() as c:
        c.execute("DELETE FROM articles WHERE id IN (SELECT unnest(?))", [drop])
    return {"panel_sites": sorted(sites), "kept": int(keep.sum()), "dropped": len(drop),
            "by_site": _site_of(a.loc[keep, "url"]).value_counts().to_dict()}


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "run"
    if arg == "run":
        for r in run(sys.argv[2:] or None):
            print(r, flush=True)
    elif arg == "coverage":
        print(coverage_report().to_string())
    elif arg == "status":
        print(store.query("SELECT * FROM site_runs").to_string() if store.exists("site_runs") else "none")
        print(store.query("SELECT query, status, count(*) n FROM frontier WHERE query LIKE 'wp:%' OR "
                          "query LIKE 'sitemap:%' GROUP BY 1, 2 ORDER BY 1, 2").to_string())
