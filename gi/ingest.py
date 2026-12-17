"""Input channel A: exported files (ProQuest TXT/RIS/CSV/XLSX/HTML).

All parsers return the same article schema:
id, channel, file, publication, agency, date, title, body, url, doc_id, source_type, language
"""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import pandas as pd
from dateutil import parser as dparser

from .config import AGENCY_PATTERNS

COLUMNS = ["id", "channel", "file", "publication", "agency", "date", "title", "body",
           "url", "doc_id", "source_type", "language"]


def article_id(title: str, date: str, publication: str) -> str:
    return hashlib.sha1(f"{title}|{date}|{publication}".lower().encode()).hexdigest()[:12]


def parse_date(s) -> str | None:
    if s is None or (isinstance(s, float) and pd.isna(s)) or str(s).strip() == "":
        return None
    try:
        return dparser.parse(str(s), fuzzy=True, default=pd.Timestamp("2000-01-01")).date().isoformat()
    except Exception:
        return None


def detect_agency(text: str, publication: str = "") -> str:
    blob = f"{publication}\n{text[:1500]}"
    for agency, pats in AGENCY_PATTERNS.items():
        if any(re.search(p, blob) for p in pats):
            return agency
    return ""


def _finish(rows: list[dict], channel: str, fname: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df["channel"] = channel
    df["file"] = fname
    df["date"] = df["date"].map(parse_date)
    df = df.fillna("")
    df["agency"] = [a or detect_agency(b, p) for a, b, p in zip(df["agency"], df["body"], df["publication"])]
    df["id"] = [article_id(t, d, p) for t, d, p in zip(df["title"], df["date"], df["publication"])]
    return df[COLUMNS]


# --- ProQuest "Text only" export ------------------------------------------------
PQ_FIELDS = {
    "Title": "title", "Publication title": "publication", "Publication date": "date",
    "Full text": "body", "Abstract": "abstract", "Document URL": "url",
    "ProQuest document ID": "doc_id", "Source type": "source_type",
    "Language of publication": "language", "Publication info": "pubinfo",
    "Author": "author", "Links": "links", "Section": "section",
}
PQ_STOP = {"Subject", "Location", "Company / organization", "Identifier / keyword", "Credit",
           "Illustration", "Copyright", "Last updated", "Database", "Publisher",
           "Place of publication", "Country of publication", "Publication subject", "ISSN",
           "Document type", "Accession number", "Dateline", "Business indexing term",
           "Classification", "People", "Word count", "Document feature", "Product name"}
_PQ_LABEL = re.compile(r"^(?P<label>[A-Z][A-Za-z /()-]{1,40}):\s?(?P<val>.*)$")
_PQ_SPLIT = re.compile(r"^_{20,}\s*$", re.M)


def parse_proquest_txt(text: str) -> list[dict]:
    blocks = _PQ_SPLIT.split(text)
    rows = []
    for b in blocks:
        if not re.search(r"^(Full text|Publication title|ProQuest document ID):", b, re.M):
            continue
        rec, cur = {}, None
        lines = b.strip("\n").splitlines()
        # Some exports put "Document N of M" then a blank line then the title.
        for line in lines:
            m = _PQ_LABEL.match(line)
            if m and m.group("label") in PQ_FIELDS:
                cur = PQ_FIELDS[m.group("label")]
                rec[cur] = m.group("val").strip()
            elif m and (cur != "body" or m.group("label") in PQ_STOP):
                cur = None  # other metadata label: stop appending
            elif cur:
                rec[cur] = (rec.get(cur, "") + "\n" + line).strip()
        if not rec.get("title"):
            heads = [l.strip() for l in lines if l.strip() and not l.startswith("Document ")]
            rec["title"] = heads[0] if heads else ""
        if not rec.get("publication") and rec.get("pubinfo"):
            rec["publication"] = rec["pubinfo"].split(";")[0].strip()
        if not rec.get("date") and rec.get("pubinfo"):
            rec["date"] = rec["pubinfo"].split(";")[-1]
        rec["body"] = rec.get("body") or rec.get("abstract", "")
        rows.append(rec)
    return rows


# --- RIS ---------------------------------------------------------------------------
RIS_MAP = {"TI": "title", "T1": "title", "JO": "publication", "T2": "publication",
           "JF": "publication", "DA": "date", "PY": "date", "Y1": "date", "UR": "url",
           "AB": "body", "N2": "body", "LA": "language", "AN": "doc_id", "M3": "source_type"}


def parse_ris(text: str) -> list[dict]:
    rows, rec, last = [], {}, None
    for line in text.splitlines():
        m = re.match(r"^([A-Z][A-Z0-9])  - ?(.*)$", line)
        if m:
            tag, val = m.groups()
            if tag == "ER":
                rows.append(rec); rec, last = {}, None; continue
            f = RIS_MAP.get(tag)
            if f:
                if f in rec and f in ("body",):
                    rec[f] += "\n" + val
                elif f not in rec or f == "date":
                    rec[f] = val if f != "date" or "date" not in rec or len(val) > len(rec[f]) else rec[f]
                last = f
            else:
                last = None
        elif last and line.strip():
            rec[last] = rec.get(last, "") + " " + line.strip()
    if rec:
        rows.append(rec)
    return rows


# --- Tabular (CSV/XLSX) with column-name heuristics ---------------------------------
TAB_HINTS = {
    "title": ["title", "headline"], "body": ["fulltext", "full text", "full_text", "body",
                                             "text", "content", "abstract"],
    "publication": ["pubtitle", "publication title", "publication", "source", "journal"],
    "date": ["pubdate", "publication date", "date", "published"],
    "url": ["documenturl", "document url", "url", "link"],
    "doc_id": ["storeid", "document id", "doc_id", "id"],
    "source_type": ["sourcetype", "source type"], "language": ["language"],
}


def parse_table(df: pd.DataFrame) -> list[dict]:
    cols = {c.lower().strip(): c for c in df.columns}
    mapping = {}
    for field, hints in TAB_HINTS.items():
        for h in hints:
            if h in cols and cols[h] not in mapping.values():
                mapping[field] = cols[h]
                break
    out = pd.DataFrame({f: df[c].astype(str) for f, c in mapping.items()})
    return out.to_dict("records")


def parse_html(text: str) -> list[dict]:
    from bs4 import BeautifulSoup
    plain = BeautifulSoup(text, "html.parser").get_text("\n")
    rows = parse_proquest_txt(plain)
    if rows:
        return rows
    return [{"title": plain.strip().splitlines()[0] if plain.strip() else "", "body": plain}]


def load_file(name: str, data: bytes, channel: str = "export") -> pd.DataFrame:
    ext = Path(name).suffix.lower()
    if ext in (".xlsx", ".xls"):
        rows = parse_table(pd.read_excel(io.BytesIO(data)))
    elif ext == ".csv":
        rows = parse_table(pd.read_csv(io.BytesIO(data)))
    else:
        text = data.decode("utf-8", errors="replace")
        if ext == ".ris" or re.search(r"^TY  - ", text, re.M):
            rows = parse_ris(text)
        elif ext in (".html", ".htm"):
            rows = parse_html(text)
        else:
            rows = parse_proquest_txt(text)
    return _finish(rows, channel, name)


# --- Bulk import from a folder (idempotent) ------------------------------------------
EXTS = {".txt", ".ris", ".csv", ".xlsx", ".xls", ".html", ".htm"}


def import_file(name: str, data: bytes, channel: str = "export") -> dict:
    """Parse one file and upsert its articles; files already imported are skipped."""
    from . import store
    h = hashlib.sha256(data).hexdigest()
    seen = store.read("ingested_files")
    if not seen.empty and h in set(seen["sha256"]):
        return {"file": name, "status": "already imported", "articles": 0}
    df = load_file(name, data, channel).drop_duplicates("id")
    n = store.upsert(df, "articles")
    store.write(pd.DataFrame([{"file": name, "sha256": h, "articles": n,
                               "imported_at": pd.Timestamp.now().isoformat(timespec="seconds")}]),
                "ingested_files", if_exists="append")
    return {"file": name, "status": "imported", "articles": n}


def import_folder(folder: Path, progress=None) -> pd.DataFrame:
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXTS)
    out = []
    for i, p in enumerate(files, 1):
        try:
            out.append(import_file(p.name, p.read_bytes()))
        except Exception as e:
            out.append({"file": p.name, "status": f"error: {e}", "articles": 0})
        if progress:
            progress(i, len(files))
    return pd.DataFrame(out)
