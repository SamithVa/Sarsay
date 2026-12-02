"""Bench the native engine (engine-rs) with the same metric as pipeline/evaluate.py.

  python -m pipeline.score_native prep                     # bench inputs -> data/processed/native/bench_<mode>.tsv
  sarsay-bench sarsay_<tag>.bin bench_<mode>.tsv pred_<tag>_<mode>.tsv     # on the target machine
  python -m pipeline.score_native score --tag <tag> --pred-dir data/processed/native/pred
  python -m pipeline.score_native table                    # size / accuracy / latency over all scored tags
  python -m pipeline.score_native compare A.jsonl B.tsv    # Python predictions vs native, top-1 agreement
"""
import argparse
import glob
import json
import os
import re

import numpy as np

from pipeline.evaluate import BENCH, EXCLUDED, lev, metric_norm

NATIVE = "data/processed/native"
REPORT = "results/native_report.json"


def bench_items():
    return [json.loads(l) for l in open(BENCH, encoding="utf-8")]


def prep(args):
    for mode in ("spaced", "nospace"):
        with open(f"{NATIVE}/bench_{mode}.tsv", "w", encoding="utf-8") as f:
            for it in bench_items():
                src = it["latin"] if mode == "spaced" else re.sub(r"\s+", "", it["latin"])
                f.write(f"{it['id']}\t{src.replace(chr(9), ' ')}\n")
    print("wrote", f"{NATIVE}/bench_{{spaced,nospace}}.tsv")


def read_pred(path):
    rows, info = {}, {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("#load_ms"):
            _, ms, desc = line.split("\t")
            info = dict(load_ms=float(ms), engine=desc)
            continue
        id_, cands, times = line.split("\t")
        rows[id_] = (cands.split("\x1f") if cands else [], [float(x) for x in times.split(",") if x])
    return rows, info


def summarize(rows):
    d = sum(r["dist"] for r in rows); L = sum(r["reflen"] for r in rows)
    t = np.array([x for r in rows for x in r["times"]])
    return dict(n=len(rows), cer=round(d / max(L, 1), 4),
                exact=round(float(np.mean([r["exact"] for r in rows])), 4),
                top5=round(float(np.mean([r["top5"] for r in rows])), 4),
                key_ms_p50=round(float(np.percentile(t, 50)), 3),
                key_ms_p95=round(float(np.percentile(t, 95)), 3),
                key_ms_max=round(float(t.max()), 3))


def score_file(path, items):
    pred, info = read_pred(path)
    rows = []
    for it in items:
        cands, times = pred[it["id"]]
        ref = metric_norm(it["khmer"])
        hyps = [metric_norm(c) for c in cands] or [""]
        rows.append(dict(id=it["id"], dist=lev(hyps[0], ref), reflen=len(ref), exact=hyps[0] == ref,
                         top5=ref in hyps, times=times or [0.0]))
    res = {"all": summarize(rows), "main_2094": summarize([r for r in rows if r["id"] not in EXCLUDED])}
    return res, info


def score(args):
    items = bench_items()
    report = json.load(open(REPORT)) if os.path.exists(REPORT) else {}
    entry = {}
    meta_path = f"{NATIVE}/sarsay_{args.tag}.json"
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        entry.update(model_mb=round(meta["bytes"] / 1e6, 1), ngrams=meta["ngrams"], theta=meta["theta"],
                     qbits=meta["qbits"], order=meta["order"],
                     sections_mb={k: round(v / 1e6, 2) for k, v in meta["sections"].items()})
    for mode in ("spaced", "nospace"):
        path = f"{args.pred_dir}/pred_{args.tag}_{mode}.tsv"
        if not os.path.exists(path):
            continue
        res, info = score_file(path, items)
        entry[mode] = res["main_2094"]          # the bench card's main set, as in the README
        entry[mode + "_all"] = res["all"]
        entry["load_ms"] = info.get("load_ms")
        print(args.tag, mode, json.dumps(entry[mode]))
    report[args.tag] = entry
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        json.dump(report, f, indent=1)


def table(args):
    report = json.load(open(REPORT))
    print(f"{'tag':<10} {'MB':>6} {'n-grams (2/3/4)':>24} {'CER sp':>7} {'CER nosp':>8} {'top5':>6} "
          f"{'p50 ms':>7} {'p95 ms':>7} {'load ms':>8}")
    for tag, e in sorted(report.items(), key=lambda x: -x[1].get("model_mb", 0)):
        ng = "/".join(f"{n / 1e6:.2f}M" for n in e.get("ngrams", [])[1:])
        sp, ns = e.get("spaced", {}), e.get("nospace", {})
        print(f"{tag:<10} {e.get('model_mb', 0):>6} {ng:>24} {sp.get('cer', 0):>7} {ns.get('cer', 0):>8} "
              f"{sp.get('top5', 0):>6} {ns.get('key_ms_p50', 0):>7} {ns.get('key_ms_p95', 0):>7} "
              f"{e.get('load_ms') or 0:>8.0f}")


def compare(args):
    py = {}
    for line in open(args.python, encoding="utf-8"):
        r = json.loads(line)
        py[r["id"]] = r["hyp"]
    nat, _ = read_pred(args.native)
    same = sum(1 for k, v in py.items() if k in nat and (nat[k][0][:1] or [""])[0] == v)
    print(f"top-1 identical: {same} / {len(py)}")
    shown = 0
    for k, v in py.items():
        n = (nat[k][0][:1] or [""])[0]
        if n != v and shown < args.show:
            print(k, "\n  py :", v, "\n  rs :", n)
            shown += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    s = sub.add_parser("score")
    s.add_argument("--tag", required=True)
    s.add_argument("--pred-dir", default=f"{NATIVE}/pred")
    sub.add_parser("table")
    c = sub.add_parser("compare")
    c.add_argument("python")
    c.add_argument("native")
    c.add_argument("--show", type=int, default=10)
    args = ap.parse_args()
    dict(prep=prep, score=score, table=table, compare=compare)[args.cmd](args)


if __name__ == "__main__":
    main()
