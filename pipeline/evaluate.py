"""Benchmark the decoder on samdei-type-bench (or the samdei dev split).

  python -m pipeline.evaluate                        # bench, spaced + spaceless input
  python -m pipeline.evaluate --split dev --n 400 --set lam_s=1.0 lam_v=0.8

Metric follows the bench card: Khmer normalization, spaces removed, lowercase,
coeng-DA = coeng-TA, ឲ = ឱ, commas dropped (except between digits); CER is total
edit distance over total reference length.  Top-5 counts an item when any of the
5 best full-buffer candidates matches exactly.  Latency is wall time per
keystroke for push() plus building the candidate bar (3 full + prefix words).
"""
import argparse
import json
import os
import random
import re
import time
from multiprocessing import Pool

import numpy as np

from engine.normalizer import normalize_khmer
from engine.decoder import Decoder

BENCH = "data/raw/samdei__samdei-type-bench/data/test.jsonl"
DEV = "data/raw/samdei__samdei-type-finetuning-data/validation/train_v2_s3.dev.parquet"
EXCLUDED = set("""
sb-0056 sb-0063 sb-0069 sb-0088 sb-0114 sb-0146 sb-0180 sb-0221 sb-0249 sb-0300
sb-0320 sb-0455 sb-0459 sb-0461 sb-0513 sb-0525 sb-0539 sb-0562 sb-0596 sb-0612
sb-0710 sb-0755 sb-0770 sb-0795 sb-0853 sb-0858 sb-0885 sb-0912 sb-0941 sb-0948
sb-1038 sb-1068 sb-1189 sb-1193 sb-1202 sb-1230 sb-1292 sb-1330 sb-1355 sb-1400
sb-1403 sb-1415 sb-1461 sb-1524 sb-1558 sb-1592 sb-1620 sb-1692 sb-1770 sb-1800
sb-1845 sb-1847 sb-1852 sb-1873 sb-1896 sb-1914 sb-1946 sb-1965 sb-2019 sb-2033
sb-2120
""".split())
DEC = None


def metric_norm(s):
    s = normalize_khmer(s)
    s = re.sub(r"(?<![0-9]),|,(?![0-9])", "", s)
    return re.sub(r"\s+", "", s).lower()


def lev(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load(split, n, seed=0):
    if split == "bench":
        items = [json.loads(l) for l in open(BENCH, encoding="utf-8")]
    else:
        import pandas as pd
        d = pd.read_parquet(DEV)
        items = [{"id": f"dev-{i}", "latin": r.latin, "khmer": r.khmer} for i, r in enumerate(d.itertuples())]
        random.Random(seed).shuffle(items)
    return items[:n] if n else items


def run_item(args):
    item, mode, latency = args
    src = item["latin"] if mode == "spaced" else re.sub(r"\s+", "", item["latin"])
    DEC.reset()
    times = []
    for ch in src:
        t = time.perf_counter()
        DEC.push(ch)
        if latency:
            DEC.candidates()
        times.append((time.perf_counter() - t) * 1000)
    # the buffer is complete here, so no end-of-buffer completion for scoring
    cands = [c for c, _ in DEC.full_candidates(5, with_prefix=False)]
    ref = metric_norm(item["khmer"])
    hyps = [metric_norm(c) for c in cands] or [""]
    return dict(id=item["id"], latin=src, ref=item["khmer"], hyp=cands[0] if cands else "",
                dist=lev(hyps[0], ref), reflen=len(ref), exact=hyps[0] == ref,
                top5=ref in hyps, times=times, inlen=len(item["latin"]))


def summarize(rows):
    d = sum(r["dist"] for r in rows); L = sum(r["reflen"] for r in rows)
    t = np.array([x for r in rows for x in r["times"]]) if rows else np.zeros(1)
    return dict(n=len(rows), cer=round(d / max(L, 1), 4),
                exact=round(float(np.mean([r["exact"] for r in rows])), 4),
                top5=round(float(np.mean([r["top5"] for r in rows])), 4),
                key_ms_p50=round(float(np.percentile(t, 50)), 2),
                key_ms_p95=round(float(np.percentile(t, 95)), 2),
                key_ms_max=round(float(t.max()), 2))


def main():
    global DEC
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="bench", choices=["bench", "dev"])
    ap.add_argument("--modes", nargs="+", default=["spaced", "nospace"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--no-latency", action="store_true", help="skip candidate-bar work per key")
    ap.add_argument("--set", nargs="*", default=[], help="decoder params, e.g. lam_s=1.0")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    params = {k: float(v) for k, v in (x.split("=") for x in args.set)}
    for k in ("beam", "loose_level", "loose_per_key"):
        if k in params:
            params[k] = int(params[k])
    DEC = Decoder(**params)
    items = load(args.split, args.n)
    report = {"split": args.split, "params": DEC.p, "results": {}}
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or args.split
    for mode in args.modes:
        t0 = time.time()
        with Pool(args.procs) as pool:
            rows = pool.map(run_item, [(it, mode, not args.no_latency) for it in items], chunksize=4)
        res = {"all": summarize(rows)}
        if args.split == "bench":
            res["main_2094"] = summarize([r for r in rows if r["id"] not in EXCLUDED])
            for lo, hi, name in [(0, 40, "<=40"), (41, 80, "41-80"), (81, 132, "81-132"), (133, 10**9, ">132")]:
                res[name] = summarize([r for r in rows if lo <= r["inlen"] <= hi and r["id"] not in EXCLUDED])
        report["results"][mode] = res
        print(mode, f"({time.time() - t0:.0f}s)", json.dumps(res, ensure_ascii=False, indent=1), flush=True)
        with open(f"{args.out}/{tag}_{mode}_predictions.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                r = dict(r); r.pop("times")
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{args.out}/{tag}_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
