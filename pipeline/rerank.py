"""Neural reranking of the decoder's top-K sentences: dump, score, tune, evaluate, latency.

  python -m pipeline.rerank dump  --split dev   --k 50      # n-best lists (CPU, multiprocess)
  python -m pipeline.rerank dump  --split bench --k 50
  python -m pipeline.rerank score --split dev   --model base   # neural LM log P per candidate (GPU)
  python -m pipeline.rerank tune  --model base               # rr_w / rr_a / rr_k on dev only
  python -m pipeline.rerank eval  --model base               # bench CER before / after
  python -m pipeline.rerank latency --model base --device cuda --n 300

n-best lists go to results/nbest/<split>_<mode>.jsonl; neural scores are added
as "nlm_<model>" (plus "nlm_<model>_ctx" when the item has dialogue context).
Tuned weights are merged into data/processed/decoder_params.json.
"""
import argparse
import json
import os
import re
import time
from multiprocessing import Pool

import numpy as np

from pipeline import evaluate as E
from engine.decoder import Decoder

NB = "results/nbest"
MODES = ("spaced", "nospace")
PARAMS = "data/processed/decoder_params.json"
GRID_W = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]
GRID_A = [0.0, 0.25, 0.5, 0.75, 1.0]
GRID_K = [5, 10, 20, 30, 50]
DEC = None
K = 50


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


BEAM = 10


def path(split, mode):
    return f"{NB}/b{BEAM}/{split}_{mode}.jsonl"


def context_text(item):
    return "\n".join(t["text"] for t in item.get("context") or [])


def _dump(args):
    item, mode = args
    src = item["latin"] if mode == "spaced" else re.sub(r"\s+", "", item["latin"])
    DEC.reset()
    for ch in src:
        DEC.push(ch)
    nb = DEC.nbest(K, with_prefix=False)
    return dict(id=item["id"], ref=item["khmer"], context=context_text(item), inlen=len(item["latin"]),
                cands=[t for t, _, _ in nb], dec=[s for _, s, _ in nb], ngram=[l for _, _, l in nb])


def cmd_dump(a):
    global DEC, K
    K = a.k
    DEC = Decoder(beam=BEAM)
    items = E.load(a.split, a.n)
    os.makedirs(f"{NB}/b{BEAM}", exist_ok=True)
    for mode in MODES:
        t0 = time.time()
        with Pool(a.procs) as pool:
            rows = pool.map(_dump, [(it, mode) for it in items], chunksize=4)
        with open(path(a.split, mode), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"{a.split} {mode}: {len(rows)} items, mean {np.mean([len(r['cands']) for r in rows]):.1f} cands, "
            f"{time.time() - t0:.0f}s")


def read(split, mode):
    return [json.loads(l) for l in open(path(split, mode), encoding="utf-8")]


def cmd_score(a):
    from engine.nlm import CharLM
    lm = CharLM.load(f"data/processed/nlm/{a.model}.pt", device=a.device)
    for mode in MODES:
        rows = read(a.split, mode)
        t0 = time.time()
        for r in rows:
            r[f"nlm_{a.model}"] = lm.score(r["cands"]) if r["cands"] else []
            if r["context"]:
                r[f"nlm_{a.model}_ctx"] = lm.score(r["cands"], r["context"]) if r["cands"] else []
        with open(path(a.split, mode), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"scored {a.split} {mode} with {a.model} in {time.time() - t0:.0f}s")


def prepared(rows):
    """Metric-normalize once: per item the edit distance of every candidate."""
    for r in rows:
        ref = E.metric_norm(r["ref"])
        r["_reflen"] = len(ref)
        r["_dist"] = [E.lev(E.metric_norm(c), ref) for c in r["cands"]]
        r["_ok"] = [d == 0 for d in r["_dist"]]
    return rows


def pick(r, model, w, a, k, ctx=False):
    n = min(k, len(r["cands"]))
    if n == 0:
        return None
    key = f"nlm_{model}_ctx" if ctx and f"nlm_{model}_ctx" in r else f"nlm_{model}"
    nl = r.get(key) if model else None
    if not nl or w == 0 and a == 0:
        return 0
    sc = [r["dec"][i] - a * r["ngram"][i] + w * nl[i] for i in range(n)]
    return int(np.argmax(sc))


def metrics(rows, model, w, a, k, ctx=False):
    d = L = ex = t5 = 0
    for r in rows:
        L += r["_reflen"]
        j = pick(r, model, w, a, k, ctx)
        if j is None:
            d += r["_reflen"]; continue
        d += r["_dist"][j]; ex += r["_ok"][j]
        if model and (w or a) and f"nlm_{model}" in r:
            n = min(k, len(r["cands"]))
            key = f"nlm_{model}_ctx" if ctx and f"nlm_{model}_ctx" in r else f"nlm_{model}"
            sc = [r["dec"][i] - a * r["ngram"][i] + w * r[key][i] for i in range(n)]
            top = np.argsort(sc)[::-1][:5]
        else:
            top = range(min(5, len(r["cands"])))
        t5 += any(r["_ok"][i] for i in top)
    n = max(len(rows), 1)
    return dict(n=len(rows), cer=round(d / max(L, 1), 4), exact=round(ex / n, 4), top5=round(t5 / n, 4))


def oracle(rows, k):
    d = L = 0
    for r in rows:
        L += r["_reflen"]
        d += min(r["_dist"][:k]) if r["cands"] else r["_reflen"]
    return round(d / max(L, 1), 4)


def cmd_tune(a):
    data = {m: prepared(read("dev", m)) for m in MODES}
    base = [metrics(data[m], None, 0, 0, 1)["cer"] for m in MODES]
    log(f"dev baseline CER {base}  oracle@k " +
        " ".join(f"{k}:{[oracle(data[m], k) for m in MODES]}" for k in GRID_K))
    res = []
    for k in GRID_K:
        for w in GRID_W:
            for al in GRID_A:
                if al > w + 1e-9:          # never let the n-gram weight go below zero
                    continue
                c = [metrics(data[m], a.model, w, al, k)["cer"] for m in MODES]
                res.append((float(np.mean(c)), k, w, al, c))
    res.sort()
    for r in res[:10]:
        log(f"  mean {r[0]:.4f}  k={r[1]} w={r[2]} a={r[3]}  {r[4]}")
    best = res[0]
    # prefer the smallest k within 0.0005 CER of the best (cheaper per keystroke)
    k_best = min(r[1] for r in res if r[0] <= best[0] + 5e-4 and r[2] == best[2] and r[3] == best[3])
    if a.dry:
        return
    params = json.load(open(PARAMS))
    params.update(rr_w=best[2], rr_a=best[3], rr_k=k_best, rr_beam=BEAM, rr_model=a.model)
    json.dump(params, open(PARAMS, "w"), indent=1)
    log(f"chosen rr_w={best[2]} rr_a={best[3]} rr_k={k_best} rr_beam={BEAM} -> {PARAMS}")


def cmd_eval(a):
    p = json.load(open(PARAMS))
    w, al, k = p["rr_w"], p["rr_a"], p["rr_k"]
    out = {"params": dict(rr_w=w, rr_a=al, rr_k=k, model=a.model), "results": {}}
    for mode in MODES:
        rows = prepared(read("bench", mode))
        main = [r for r in rows if r["id"] not in E.EXCLUDED]
        res = {"baseline": metrics(main, None, 0, 0, 1), "reranked": metrics(main, a.model, w, al, k),
               "oracle@k": oracle(main, k)}
        for lo, hi, name in [(0, 40, "<=40"), (41, 80, "41-80"), (81, 132, "81-132"), (133, 10**9, ">132")]:
            sub = [r for r in main if lo <= r["inlen"] <= hi]
            res[name] = {"baseline": metrics(sub, None, 0, 0, 1)["cer"], "reranked": metrics(sub, a.model, w, al, k)["cer"]}
        ctxrows = [r for r in rows if r["context"]]
        res["with_context_items"] = {"n": len(ctxrows), "baseline": metrics(ctxrows, None, 0, 0, 1)["cer"],
                                     "reranked": metrics(ctxrows, a.model, w, al, k)["cer"],
                                     "reranked_ctx": metrics(ctxrows, a.model, w, al, k, ctx=True)["cer"]}
        out["results"][mode] = res
        log(mode, json.dumps(res, ensure_ascii=False, indent=1))
        with open(f"results/bench_{mode}_reranked_predictions.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                j = pick(r, a.model, w, al, k)
                f.write(json.dumps(dict(id=r["id"], ref=r["ref"], before=r["cands"][0] if r["cands"] else "",
                                        after=r["cands"][j] if j is not None else ""), ensure_ascii=False) + "\n")
    json.dump(out, open("results/bench_rerank_report.json", "w"), ensure_ascii=False, indent=1)


def cmd_latency(a):
    from engine.nlm import CharLM
    import torch
    dec = Decoder()
    lm = CharLM.load(f"data/processed/nlm/{a.model}.pt", device=a.device, threads=a.threads)
    items = [it for it in E.load("bench", 0)][:a.n]
    out = {}
    for mode in MODES:
        for on in (False, True):
            dec.set_reranker(lm if on else None)
            dec.reset()
            t_all, t_rr = [], []
            for it in items:
                src = it["latin"] if mode == "spaced" else re.sub(r"\s+", "", it["latin"])
                dec.reset()
                for ch in src:
                    t = time.perf_counter()
                    dec.push(ch)
                    dec.candidates()
                    if a.device.startswith("cuda"):
                        torch.cuda.synchronize()
                    t_all.append((time.perf_counter() - t) * 1000)
            t = np.array(t_all)
            out[f"{mode}_{'rerank' if on else 'base'}"] = dict(
                p50=round(float(np.percentile(t, 50)), 2), p95=round(float(np.percentile(t, 95)), 2),
                max=round(float(t.max()), 2), keys=len(t))
            log(mode, "rerank" if on else "base", out[f"{mode}_{'rerank' if on else 'base'}"])
    json.dump(dict(device=a.device, model=a.model, k=dec.p["rr_k"], rerank_beam=dec.p["rr_beam"],
                   base_beam=dec.p["beam"], items=len(items), ms_per_key=out),
              open(f"results/latency_{a.model}_{a.device.split(':')[0]}.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "score", "tune", "eval", "latency"])
    ap.add_argument("--split", default="dev", choices=["dev", "bench"])
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--beam", type=int, default=10, help="decoder beam of the n-best dump to use")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--model", default="base")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--dry", action="store_true", help="tune: print the grid, do not write params")
    a = ap.parse_args()
    global BEAM
    BEAM = a.beam
    {"dump": cmd_dump, "score": cmd_score, "tune": cmd_tune, "eval": cmd_eval, "latency": cmd_latency}[a.cmd](a)


if __name__ == "__main__":
    main()
