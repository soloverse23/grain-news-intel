"""Knowledge store: one DuckDB file holding every stage's output.

Columnar storage scales to millions of articles; every stage table is keyed by article
`id`, so stages can be resumed and only new articles are processed (idempotent upserts).
"""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import duckdb
import pandas as pd

from .config import ds_dir

_lock = threading.RLock()
_con = None
_depth = 0

STAGE_CHAIN = ["articles", "clean", "dedup", "relevance", "extraction", "topics"]


@contextmanager
def session(timeout: float = 300):
    """Short-lived connection: opened on first use, closed when the outermost call returns,
    so the UI and background jobs (crawler, pipeline) can share the file. A process
    waits (up to `timeout` s) while another one holds the write lock."""
    global _con, _depth
    with _lock:
        if _con is None:
            db = str(ds_dir() / "knowledge.duckdb")
            t0 = time.time()
            while True:
                try:
                    _con = duckdb.connect(db)
                    break
                except duckdb.IOException as e:
                    if "lock" not in str(e).lower() or time.time() - t0 > timeout:
                        raise
                    time.sleep(0.5)
        _depth += 1
        try:
            yield _con
        finally:
            _depth -= 1
            if _depth == 0:
                _con.close()
                _con = None


def con() -> duckdb.DuckDBPyConnection:
    if _con is None:
        raise RuntimeError("store.con() used outside store.session()")
    return _con


def _has(table: str) -> bool:
    with session():
        return bool(con().execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?",
                              [table]).fetchall()[0][0])


def write(df: pd.DataFrame, table: str, if_exists: str = "replace") -> None:
    with session():
        c = con()
        c.register("_df", df)
        if if_exists == "append" and _has(table):
            cols = ", ".join(f'"{x}"' for x in df.columns)
            c.execute(f'INSERT INTO "{table}" ({cols}) SELECT {cols} FROM _df')
        else:
            c.execute(f'CREATE OR REPLACE TABLE "{table}" AS SELECT * FROM _df')
        c.unregister("_df")


def upsert(df: pd.DataFrame, table: str, key: str = "id") -> int:
    """Insert rows whose key is new; replace rows whose key exists. Returns rows written."""
    if df.empty:
        return 0
    df = df.drop_duplicates(key, keep="last")   # one row per key, also within the batch
    with session():
        if not _has(table):
            write(df, table)
            return len(df)
        c = con()
        c.register("_df", df)
        c.execute(f'DELETE FROM "{table}" WHERE "{key}" IN (SELECT "{key}" FROM _df)')
        cols = ", ".join(f'"{x}"' for x in df.columns)
        c.execute(f'INSERT INTO "{table}" ({cols}) SELECT {cols} FROM _df')
        c.unregister("_df")
    return len(df)


def read(table: str, columns: list[str] | None = None, where: str | None = None) -> pd.DataFrame:
    with session():
        if not _has(table):
            return pd.DataFrame()
        cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"
        q = f'SELECT {cols} FROM "{table}"' + (f" WHERE {where}" if where else "")
        return con().execute(q).df()


def query(sql: str, params: list | None = None) -> pd.DataFrame:
    with session():
        return con().execute(sql, params or []).df()


def count(table: str) -> int:
    with session():
        return int(con().execute(f'SELECT count(*) FROM "{table}"').fetchall()[0][0]) if _has(table) else 0


def exists(table: str) -> bool:
    return count(table) > 0


def drop(table: str) -> None:
    with session():
        con().execute(f'DROP TABLE IF EXISTS "{table}"')


def missing_ids(src: str, dst: str) -> pd.DataFrame:
    """Ids present in src but not yet processed into dst (resumable stages)."""
    with session():
        if not _has(dst):
            return read(src, ["id"])
        return query(f'SELECT s.id FROM "{src}" s ANTI JOIN "{dst}" d ON s.id = d.id')


def log_run(stage: str, info: dict) -> None:
    row = pd.DataFrame([{"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "stage": stage, "info": json.dumps(info, default=str)}])
    write(row, "runs", if_exists="append")


FUNNEL_ORDER = ["collected", "after_preprocessing", "after_exact_dedup", "after_near_dedup",
                "prefilter_candidates", "relevant", "extracted"]


def set_funnel(step: str, n: int, note: str = "") -> None:
    f = read("funnel")
    f = f[f["step"] != step] if not f.empty else pd.DataFrame(columns=["step", "n", "note"])
    f = pd.concat([f, pd.DataFrame([{"step": step, "n": int(n), "note": note}])])
    f["o"] = f["step"].map({s: i for i, s in enumerate(FUNNEL_ORDER)}).fillna(99)
    write(f.sort_values("o").drop(columns="o").reset_index(drop=True), "funnel")


def reset_downstream(from_table: str) -> None:
    if from_table in STAGE_CHAIN:
        for t in STAGE_CHAIN[STAGE_CHAIN.index(from_table) + 1:]:
            drop(t)
        drop("funnel")
