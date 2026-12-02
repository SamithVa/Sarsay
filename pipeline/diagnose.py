"""Error analysis: why the reference is not the decoder's 1-best (dev split by default).

  python -m pipeline.diagnose --n 3000 --procs 32 [--split dev] [--set beam=40]

For each item (spaceless input) the lattice is searched for a path whose Khmer equals
the reference (metric normalization).  Buckets:

  correct        1-best == reference
  search         reference reachable and scores higher than the 1-best: beam pruning lost it
  model          reference reachable but scores lower: lexicon costs / LM prefer another path
  untyped_punct  reference ends in or contains punctuation the user did not type (។ ? ...)
  unreachable    no lattice path spells the reference; the first point where every partial
                 path stops is classified as
     oov_khmer       no lexicon entry has Khmer that continues the reference there
     latin_variant   lexicon has the Khmer, but none of its keys matches what was typed
     pruned_topk     a key matches, but the right Khmer was cut by the per-key top_k
     other           (numbers, Latin words, ...)

Writes results/diagnose_<split>.json (counts, CER share) and _examples.jsonl.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from multiprocessing import Pool

from pipeline import evaluate as E
from engine.decoder import Decoder
from engine.lm import BOS, EOS
from engine.normalizer import normalize_khmer, syllables

DEC = None
REV = None          # normalized khmer -> set of latin keys (full lexicon file, before pruning)
PUNCT_OUT = set("។?!៕៖:;\"«»()-/%")


def norm(s):
    return E.metric_norm(s)


def load_reverse(path="data/processed/lexicon.tsv"):
    rev = defaultdict(set)
    for line in open(path, encoding="utf-8"):
        if line.startswith("#"):
            continue
        key, kh, *_ = line.rstrip("\n").split("\t")
        if key and kh:
            rev[norm(kh)].add(key)
    return rev


def gold_search(gold):
    """Best decoder score of a path spelling `gold`; plus the reach table."""
    p = DEC.p
    lat = DEC.lat
    N = len(lat)
    # states[j] = {(g, lmstate): score}
    states = [dict() for _ in range(N + 1)]
    states[0][(0, (BOS,))] = 0.0
    for j in range(1, N + 1):
        cur = states[j]
        for i, e in lat.edges_in[j]:
            if not states[i]:
                continue
            t = norm(e.khmer) if e.khmer else ""
            seg = p["lam_v"] * e.cost + (p["lam_s"] if e.toks else 0.0)
            for (g, st), sc in states[i].items():
                if t and not gold.startswith(t, g):
                    continue
                if e.toks:
                    lp, st2 = DEC.lm.advance(st, e.toks)
                else:
                    lp, st2 = 0.0, st
                k = (g + len(t), st2)
                v = sc + p["lm_w"] * lp - seg
                if v > cur.get(k, -1e18):
                    cur[k] = v
    best = None
    for (g, st), sc in states[N].items():
        if g == len(gold):
            v = sc + p["lm_w"] * DEC.lm.score(st, EOS)
            best = v if best is None else max(best, v)
    return best, states


def classify_unreachable(states, gold, s):
    gmax, where = -1, []
    for j, d in enumerate(states):
        for (g, _) in d:
            if g > gmax:
                gmax, where = g, [j]
            elif g == gmax and j not in where:
                where.append(j)
    rest = gold[gmax:]
    if rest and rest[0] in PUNCT_OUT:
        return "untyped_punct", gmax, where
    if rest and (rest[0].isascii()):
        return "other", gmax, where
    # Khmer strings from the lexicon that continue the reference at gmax
    cands = [rest[:n] for n in range(1, min(len(rest), 30) + 1) if rest[:n] in REV]
    if not cands:
        return "oov_khmer", gmax, where
    for kh in cands:
        for k in REV[kh]:
            if any(s.startswith(k, j) for j in where):
                return "pruned_topk", gmax, where
    return "latin_variant", gmax, where


def run(item):
    src = re.sub(r"\s+", "", item["latin"])
    gold = norm(item["khmer"])
    DEC.reset()
    for ch in src:
        DEC.push(ch)
    nb = DEC.nbest(1, with_prefix=False)
    hyp, hsc = (nb[0][0], nb[0][1]) if nb else ("", -1e18)
    d = E.lev(norm(hyp), gold)
    out = dict(id=item["id"], latin=src, ref=item["khmer"], hyp=hyp, dist=d, reflen=len(gold))
    if d == 0:
        out["bucket"] = "correct"; return out
    if gold and gold[-1] in PUNCT_OUT and not src.endswith((".", "?", "!", ":")):
        # the reference's final mark was not typed: score the rest
        g2 = gold.rstrip("".join(PUNCT_OUT))
        if norm(hyp) == g2:
            out["bucket"] = "untyped_punct"; return out
    gsc, states = gold_search(gold)
    if gsc is not None:
        out["bucket"] = "search" if gsc > hsc + 1e-6 else "model"
        out["margin"] = round(hsc - gsc, 2)
        return out
    b, g, where = classify_unreachable(states, gold, DEC.lat.s)
    out["bucket"] = "unreachable:" + b
    out["at_latin"] = [src[j:j + 12] for j in where[:3]]
    out["at_khmer"] = gold[g:g + 12]
    return out


def main():
    global DEC, REV
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "bench"])
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    params = {k: float(v) for k, v in (x.split("=") for x in a.set)}
    if "beam" in params:
        params["beam"] = int(params["beam"])
    DEC = Decoder(**params)
    REV = load_reverse()
    items = E.load(a.split, a.n)
    with Pool(a.procs) as pool:
        rows = pool.map(run, items, chunksize=8)
    tot_d = sum(r["dist"] for r in rows); tot_l = sum(r["reflen"] for r in rows)
    cnt, dist = Counter(), Counter()
    for r in rows:
        cnt[r["bucket"]] += 1; dist[r["bucket"]] += r["dist"]
    rep = {"n": len(rows), "cer": round(tot_d / tot_l, 4), "params": {k: DEC.p[k] for k in ("beam",)},
           "buckets": {b: {"items": cnt[b], "cer_share": round(dist[b] / tot_l, 4)}
                       for b in sorted(cnt, key=lambda b: -dist[b])}}
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    tag = a.tag or a.split
    json.dump(rep, open(f"results/diagnose_{tag}.json", "w"), ensure_ascii=False, indent=1)
    with open(f"results/diagnose_{tag}_examples.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            if r["bucket"] != "correct":
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
