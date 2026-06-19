"""Evaluate the SHIPPED pipeline against the 180-example gold set.

Exercises the real production code path (src.llm prompts + clients, embed_sectors,
ranking) on nvidia/eval/gold.csv and reports top-1 accuracy. Requires TAXONOMY=nvidia
and OPENAI_API_KEY. Results (describe + classify calls) are cached to nvidia/eval/.cache
so re-runs are free.

Run:  python -m nvidia.eval.evaluate         (or: python nvidia/eval/evaluate.py)
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import settings
from src.embeddings.customtools_provider import CustomToolsEmbeddingProvider
from src.llm.factory import build_llm_client
from src.pipeline.descriptions import normalize_keywords
from src.pipeline.ranking import top_candidates
from src.pipeline.sectors import embed_sectors

HERE = Path(__file__).resolve().parent
GOLD = HERE / "gold.csv"
CACHE = HERE / ".cache.json"


def _load_cache() -> dict:
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def main() -> None:
    if settings.taxonomy != "nvidia":
        raise SystemExit("set TAXONOMY=nvidia in .env to evaluate the NVIDIA method")
    gold = pd.read_csv(GOLD, dtype={"id": str}).fillna({"context": ""})
    llm = build_llm_client()
    emb = CustomToolsEmbeddingProvider()
    cache = _load_cache()

    # industry vectors via the shipped enrich + embed path
    sectors = embed_sectors(emb, llm=llm)
    sec_emb = np.stack(sectors["embedding"].to_numpy())

    # 1. keyword "description" per tag (shipped describe prompt), cached
    def describe(r):
        key = f"d::{r.source}::{r.id}"
        if key in cache:
            return cache[key]
        kw = normalize_keywords(llm.describe(r["name"], r.source, str(r.context)).description)
        cache[key] = kw
        return kw

    with ThreadPoolExecutor(max_workers=settings.llm.max_concurrency) as pool:
        kws = list(pool.map(describe, [r for _, r in gold.iterrows()]))
    CACHE.write_text(json.dumps(cache))

    # 2. embed + top-5 shortlist
    tag_emb = np.asarray(emb.embed_normalized([k or n for k, n in zip(kws, gold["name"])]),
                         dtype=np.float32)
    cands = top_candidates(tag_emb, sec_emb, sectors, top_n=settings.ranking.top_n)

    # 3. verification gate -> single pick or NONE, cached
    def classify(args):
        i, r = args
        codes = "|".join(c["division_code"] for c in cands[i])
        key = f"c::{r.source}::{r.id}::{codes}::{kws[i]}"
        if key in cache:
            return cache[key]
        res = llm.classify(r["name"], kws[i], cands[i])
        pick = res.picks[0].division_code if res.picks else "NONE"
        cache[key] = pick
        return pick

    with ThreadPoolExecutor(max_workers=settings.llm.max_concurrency) as pool:
        preds = list(pool.map(classify, list(enumerate([r for _, r in gold.iterrows()]))))
    CACHE.write_text(json.dumps(cache))

    gold["pred"] = preds
    gold["correct"] = gold["pred"] == gold["gold"]
    acc = gold["correct"].mean()
    print(f"\nSHIPPED pipeline vs gold ({len(gold)} examples): top-1 accuracy = {acc:.3f}")
    for s in ["crunchbase", "openalex", "regpat"]:
        d = gold[gold.source == s]
        print(f"  {s:11} acc={d.correct.mean():.3f}  (n={len(d)})")
    # balanced view
    real = gold[gold.gold != "NONE"]
    none = gold[gold.gold == "NONE"]
    print(f"  real-topic acc={real.correct.mean():.3f} (n={len(real)})  "
          f"abstain recall={ (none.pred=='NONE').mean():.3f} (n={len(none)})")
    out = HERE / "last_eval.csv"
    gold[["source", "id", "name", "gold", "pred", "correct"]].to_csv(out, index=False)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
