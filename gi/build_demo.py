"""Build the prepared demo dataset (synthetic corpus with a planted news effect)."""
import os

os.environ["GI_DATASET"] = "demo"

import pandas as pd  # noqa: E402

from gi import config, demo, engine, ingest, prices  # noqa: E402


def build(effect_size: float = 0.03) -> None:
    config.set_dataset("demo")
    engine.reset_corpus(keep_prices=False)
    info = demo.generate(effect_size=effect_size)
    for p in info["files"]:
        ingest.import_file(p.name, p.read_bytes())
    pr = pd.read_csv(info["prices"])
    for inst, g in pr.groupby("instrument"):
        prices.import_prices(g[["date", "close"]].to_csv(index=False).encode(), f"demo_{inst}.csv", inst)
    engine.run_corpus("lexicon")
    if os.environ.get("GI_SKIP_TRAIN") != "1":
        engine.train_engine()


if __name__ == "__main__":
    build()
    print("demo dataset ready")
