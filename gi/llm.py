"""Claude access: structured JSON outputs, per-request disk cache, Message Batches for bulk
runs, and a cost estimate before any bulk run.

Cache key = model + system prompt + user text + schema, so an article is never processed
twice with the same prompt/schema version; changing the prompt or schema invalidates it.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from .config import BATCH_THRESHOLD, CACHE_DIR, LLM_WORKERS, PRICES

_client = None


def available() -> bool:
    if os.environ.get("GI_OFFLINE") == "1":
        return False
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").exists()


def client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(max_retries=4)
    return _client


def _key(model, system, user, schema) -> str:
    return hashlib.sha256(json.dumps([model, system, user, schema], sort_keys=True).encode()).hexdigest()[:32]


def _cache_get(k):
    p = CACHE_DIR / f"{k}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _cache_put(k, data):
    (CACHE_DIR / f"{k}.json").write_text(json.dumps(data))


def _params(system, user, schema, model, effort, max_tokens):
    return dict(model=model, max_tokens=max_tokens,
                # cache_control lets repeated requests reuse the system prompt when it is long
                # enough for the model's minimum cacheable prefix.
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})


def _parse(resp) -> dict:
    if resp.stop_reason == "refusal":
        raise RuntimeError("model declined the request")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("output truncated (max_tokens)")
    data = json.loads(next(b.text for b in resp.content if b.type == "text"))
    data["_model"] = resp.model
    return data


def json_call(system: str, user: str, schema: dict, model: str, effort: str = "medium",
              max_tokens: int = 4000) -> dict:
    import anthropic
    k = _key(model, system, user, schema)
    if (hit := _cache_get(k)) is not None:
        return hit
    params = _params(system, user, schema, model, effort, max_tokens)
    try:
        resp = client().beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                             fallbacks="default", **params)
    except anthropic.BadRequestError:
        resp = client().messages.create(**params)
    data = _parse(resp)
    _cache_put(k, data)
    return data


def map_parallel(fn: Callable, items: list, progress: Callable | None = None) -> list:
    out = [None] * len(items)

    def run(i):
        try:
            return i, fn(items[i])
        except Exception as e:
            return i, {"_error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(max_workers=LLM_WORKERS) as ex:
        for done, (i, r) in enumerate(ex.map(run, range(len(items))), 1):
            out[i] = r
            if progress:
                progress(done, len(items))
    return out


def run_many(system: str, users: list[str], schema: dict, model: str, effort: str, max_tokens: int,
             progress: Callable | None = None, poll_seconds: int = 30) -> list[dict]:
    """Process many requests: cached results first; the rest through the Message Batches
    API (50% price) when there are more than BATCH_THRESHOLD, otherwise in parallel."""
    keys = [_key(model, system, u, schema) for u in users]
    out = [_cache_get(k) for k in keys]
    todo = [i for i, r in enumerate(out) if r is None]
    if not todo:
        return out
    if len(todo) <= BATCH_THRESHOLD:
        res = map_parallel(lambda i: json_call(system, users[i], schema, model, effort, max_tokens), todo, progress)
        for i, r in zip(todo, res):
            out[i] = r
        return out

    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    c = client()
    for start in range(0, len(todo), 50000):  # well below the 100,000-request batch limit
        part = todo[start:start + 50000]
        reqs = [Request(custom_id=str(i), params=MessageCreateParamsNonStreaming(
            **_params(system, users[i], schema, model, effort, max_tokens))) for i in part]
        batch = c.messages.batches.create(requests=reqs)
        (CACHE_DIR / "batches.log").open("a").write(f"{batch.id}\t{len(part)}\n")
        while True:
            b = c.messages.batches.retrieve(batch.id)
            if progress:
                rc = b.request_counts
                progress(start + rc.succeeded + rc.errored, len(todo))
            if b.processing_status == "ended":
                break
            time.sleep(poll_seconds)
        for r in c.messages.batches.results(batch.id):
            i = int(r.custom_id)
            if r.result.type == "succeeded":
                try:
                    data = _parse(r.result.message)
                    _cache_put(keys[i], data)
                    out[i] = data
                except Exception as e:
                    out[i] = {"_error": str(e)}
            else:
                out[i] = {"_error": f"batch result {r.result.type}"}
    return out


def estimate_cost(system: str, users: list[str], model: str, out_tokens: int, sample: int = 20) -> dict:
    """Input tokens measured with count_tokens on a sample (char-based estimate offline);
    output tokens from the expected size of one structured answer."""
    keys = [_key(model, system, u, None) for u in users]
    n = len(users)
    if n == 0:
        return {"requests": 0, "usd_standard": 0.0, "usd_batch": 0.0}
    idx = list(range(0, n, max(1, n // sample)))[:sample]
    if available():
        tok = [client().messages.count_tokens(model=model, system=system,
                                              messages=[{"role": "user", "content": users[i]}]).input_tokens
               for i in idx]
        method = "count_tokens on sample"
    else:
        tok = [(len(system) + len(users[i])) / 3.6 for i in idx]
        method = "character-based approximation"
    avg_in = sum(tok) / len(tok)
    pin, pout = PRICES.get(model, (4.0, 20.0))
    usd = n * (avg_in * pin + out_tokens * pout) / 1e6
    return {"requests": n, "avg_input_tokens": round(avg_in), "output_tokens_each": out_tokens,
            "usd_standard": round(usd, 2), "usd_batch": round(usd / 2, 2), "method": method, "model": model}
