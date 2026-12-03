"""Build the multi-variant lexicon (spec 5.1) from all romanized/Khmer sources.

  python -m pipeline.build_lexicon [--procs 96] [--em-sample 200000] [--em-iters 3]
  python -m pipeline.build_lexicon --counts-cache data/processed/align_counts.pkl \
      --min-count 1 --min-p 0.001 --out data/processed/lexicon_x.tsv     # re-prune only (seconds)

Outputs in data/processed/:
  syllables.tsv   syllable  piece  count  logp          (syllable emission table)
  lexicon.tsv     latin_key khmer  cost   count source  (cost = -log P(latin | khmer))
  align_stats.json
"""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import pandas as pd

from engine.normalizer import normalize_khmer, syllables, latin_key
from pipeline import align as A

RAW = "data/raw"
OUT = "data/processed"
MODEL = None
_MIXED = re.compile(r"[A-Za-z][\u1780-\u17ff]|[\u1780-\u17ff][A-Za-z]")
PRUNE = dict(min_count=1, min_p=0.0, min_q=0.005, alpha=0.0, out=f"{OUT}/lexicon.tsv")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ sources
def bench_khmer():
    keys = set()
    for line in open(f"{RAW}/samdei__samdei-type-bench/data/test.jsonl", encoding="utf-8"):
        b = json.loads(line)
        for k in [b["khmer"]] + b["khmer_variants"]:
            keys.add(re.sub(r"\s", "", normalize_khmer(k)))
    return keys


def load_pairs(akkhara=""):
    """akkhara: comma list of Akkhara-Sing-Khmer parts: pairs, nolazy (pairs without the
    lazy profile), manual, generated (the two lexicon configs)."""
    pairs = []
    parts = set(akkhara.split(",")) if akkhara else set()
    if parts:
        from pipeline import akkhara as AK
        if parts & {"pairs", "nolazy"}:
            pairs += AK.sentence_pairs(("lazy",) if "nolazy" in parts else ())
        log("loaded Akkhara sentence pairs", len(pairs))
    for f in sorted(glob.glob(f"{RAW}/samdei__samdei-type-finetuning-data/**/*.parquet", recursive=True)):
        if "/mrt_lists/" in f or "/validation/" in f:
            continue
        d = pd.read_parquet(f, columns=["latin", "khmer"])
        pairs += list(zip(d.latin, d.khmer))
        log("loaded", f.split("/")[-1], len(d))
    word_pairs = []
    ch = f"{RAW}/Chhunneng__khmer-text-transliteration"
    for line in open(f"{ch}/khmer_text_transliteration/data/raw/eng_khm_data.txt", encoding="utf-8"):
        if ":" in line:
            k, l = line.rsplit(":", 1)
            word_pairs.append((l.strip(), k.strip()))
    for f in glob.glob(f"{ch}/1000-most-common-khmer-words/*.txt") + \
            glob.glob(f"{ch}/khmer-english-transliteration/*.txt"):
        for line in open(f, encoding="utf-8"):
            if "=" in line:
                k, ls = line.split("=", 1)
                for l in ls.split(","):
                    if l.strip():
                        word_pairs.append((l.strip(), k.strip()))
    ke = f"{RAW}/pheasaKhmer__khmer-engine/src/khmer_engine/data/chat_spellings.tsv"
    for line in open(ke, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2 and not line.startswith("#"):
            word_pairs.append((p[0], p[1]))
    if parts & {"manual", "generated"}:
        word_pairs += AK.word_pairs("manual" in parts, "generated" in parts)
    log("word-level pairs", len(word_pairs))
    return pairs, word_pairs


def khmer_vocab():
    """Khmer-only word lists (no romanization) -> romanized from the syllable table."""
    words = Counter()
    d = pd.read_parquet(glob.glob(f"{RAW}/seanghay__khmer-dictionary-44k/data/*.parquet")[0])
    for w in d.word:
        words[w] += 1
    for f in [f"{RAW}/netra-ai-lab__AkaraAlpha/khmer_transliterator/weights/khmer_dictionary.txt",
              f"{RAW}/Chhunneng__khmer-text-transliteration/khmer_text_transliteration/data/raw/khmer_words.txt"]:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                words[line.strip()] += 1
    for line in open(f"{RAW}/pheasaKhmer__khmer-engine/src/khmer_engine/data/sample/lexicon.tsv", encoding="utf-8"):
        if not line.startswith("#") and line.strip():
            words[line.split("\t")[0]] += 1
    out = set()
    for w in words:
        w = normalize_khmer(w)
        if w and re.fullmatch(r"[ក-៿]+", w):
            out.add(w)
    return sorted(out)


# ------------------------------------------------------------------ workers
def _prep(pair):
    la, kh = pair
    if not isinstance(la, str) or not isinstance(kh, str):
        return None
    toks = A.prep_latin(la)
    ks = A.prep_khmer(kh)
    if not toks or not ks or len(ks) > 70 or sum(map(len, toks)) > 260:
        return None
    return toks, ks


def _align_chunk(chunk):
    syl_c, tok_c = Counter(), Counter()
    n = kept = 0
    tot = 0.0
    for item in chunk:
        toks, ks = item
        r = A.align(MODEL, ks, toks)
        n += 1
        if r is None:
            continue
        sc, ali = r
        per = sc / max(1, len(ks))
        if per < -6.0:          # poor alignment: probably a bad pair, skip counting
            continue
        kept += 1
        tot += per
        for syl, piece, _ in ali:
            syl_c[(syl, piece)] += 1
        for key, khs in A.token_entries(toks, ali):
            if key:
                tok_c[(key, khs)] += 1
    return syl_c, tok_c, n, kept, tot


def run_pass(items, procs, chunk=400):
    syl_c, tok_c = Counter(), Counter()
    n = kept = 0
    tot = 0.0
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    with Pool(procs) as pool:
        for i, (s, t, a, b, c) in enumerate(pool.imap_unordered(_align_chunk, chunks)):
            syl_c.update(s); tok_c.update(t); n += a; kept += b; tot += c
            if i % 500 == 0:
                log(f"  chunk {i}/{len(chunks)}")
    return syl_c, tok_c, n, kept, tot / max(kept, 1)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=96)
    ap.add_argument("--em-sample", type=int, default=200000)
    ap.add_argument("--em-iters", type=int, default=3)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--counts-cache", default="",
                    help="pickle of final alignment counts; reused if it exists (skips alignment)")
    ap.add_argument("--min-count", type=int, default=1, help="token pairs seen fewer times are dropped")
    ap.add_argument("--min-p", type=float, default=0.0, help="min P(latin | khmer) of a token pair")
    ap.add_argument("--min-q", type=float, default=0.005, help="min P(khmer | latin) of a token pair")
    ap.add_argument("--alpha", type=float, default=0.0, help="add-alpha smoothing of P(latin | khmer)")
    ap.add_argument("--out", default=f"{OUT}/lexicon.tsv")
    ap.add_argument("--akkhara", default="", help="add muyleanging/Akkhara-Sing-Khmer parts, e.g. pairs,manual")
    args = ap.parse_args()
    PRUNE.update(min_count=args.min_count, min_p=args.min_p, min_q=args.min_q, alpha=args.alpha, out=args.out)
    os.makedirs(OUT, exist_ok=True)
    global MODEL
    random.seed(0)

    if args.counts_cache and os.path.exists(args.counts_cache):
        import pickle
        syl_c, tok_c, stats = pickle.load(open(args.counts_cache, "rb"))
        log("reusing alignment counts from", args.counts_cache)
        return write_outputs(syl_c, tok_c, stats)
    banned = bench_khmer()
    pairs, word_pairs = load_pairs(args.akkhara)
    seen, uniq = set(), []
    dropped = 0
    for la, kh in pairs:
        if not isinstance(la, str) or not isinstance(kh, str):
            continue
        if re.sub(r"\s", "", normalize_khmer(kh)) in banned:
            dropped += 1
            continue
        if (la, kh) not in seen:
            seen.add((la, kh)); uniq.append((la, kh))
    log(f"sentence pairs: {len(pairs)} -> {len(uniq)} unique, {dropped} dropped (in bench)")
    random.shuffle(uniq)
    if args.max_pairs:
        uniq = uniq[:args.max_pairs]
    with Pool(args.procs) as pool:
        items = [x for x in pool.imap(_prep, uniq + word_pairs * 3, chunksize=2000) if x]
    log("prepared", len(items))

    MODEL = A.Model()
    sample = items[:args.em_sample]
    stats = {}
    for it in range(args.em_iters):
        syl_c, _, n, kept, avg = run_pass(sample, args.procs)
        log(f"EM iter {it}: aligned {kept}/{n}, avg logp/syl {avg:.3f}, table {len(syl_c)}")
        stats[f"em{it}"] = dict(n=n, kept=kept, avg=avg)
        MODEL = A.Model(Counter({k: v for k, v in syl_c.items() if v >= 2}))
    syl_c, tok_c, n, kept, avg = run_pass(items, args.procs)
    log(f"final: aligned {kept}/{n}, avg {avg:.3f}, syl pairs {len(syl_c)}, token pairs {len(tok_c)}")
    stats["final"] = dict(n=n, kept=kept, avg=avg)
    if args.counts_cache:
        import pickle
        pickle.dump((syl_c, tok_c, stats), open(args.counts_cache, "wb"))
    write_outputs(syl_c, tok_c, stats)


def write_outputs(syl_c, tok_c, stats):

    # ---- syllable emission table
    syl_tot = Counter()
    for (s, p), c in syl_c.items():
        syl_tot[s] += c
    syl_rows = []
    for (s, p), c in syl_c.items():
        if c >= 2 and p:
            lp = math.log(c / syl_tot[s])
            if lp > math.log(0.005):
                syl_rows.append((s, p, c, lp))
    syl_rows.sort(key=lambda r: (r[0], -r[2]))
    with open(PRUNE["out"].replace("lexicon", "syllables"), "w", encoding="utf-8") as f:
        for r in syl_rows:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.4f}\n")
    log("syllable rows", len(syl_rows))

    # ---- token entries: cost = -log P(latin | khmer)
    entries = {}   # (latin, khmer) -> [cost, count, source]
    kh_tot, lat_tot = Counter(), Counter()
    for (l, ks), c in tok_c.items():
        kh_tot["".join(ks)] += c
        lat_tot[l] += c
    for (l, ks), c in tok_c.items():
        k = "".join(ks)
        if c < PRUNE["min_count"] or len(l) > 30:
            continue
        if _MIXED.search(k):    # Khmer glued to a Latin word ("knhomin" -> ខ្ញុំin): alignment junk
            continue
        p = c / (kh_tot[k] + PRUNE["alpha"])     # alpha: rare Khmer forms get no free cost-0 entry
        if p < PRUNE["min_p"] or c / lat_tot[l] < PRUNE["min_q"]:   # rare reading of this key: alignment noise
            continue
        entries[(l, k)] = [-math.log(p), c, "pair"]

    # ---- syllable entries (compose unseen words)
    piece_tot = Counter()
    for s, p, c, lp in syl_rows:
        piece_tot[p] += c
    for s, p, c, lp in syl_rows:
        if c >= 3 and c / piece_tot[p] >= 0.002 and (p, s) not in entries:
            entries[(p, s)] = [-lp, c, "syl"]

    # ---- dictionary words romanized through the syllable table
    table = defaultdict(list)
    for s, p, c, lp in syl_rows:
        table[s].append((lp, p))
    for s in table:
        table[s].sort(reverse=True); table[s] = table[s][:4]
    vocab = khmer_vocab()
    added = 0
    for w in vocab:
        ss = syllables(w)
        if len(ss) < 2 or len(ss) > 8 or any(s not in table for s in ss):
            continue
        beams = [(0.0, "")]
        for s in ss:
            beams = sorted(((lp0 + lp, r + p) for lp0, r in beams for lp, p in table[s]), reverse=True)[:6]
        best = beams[0][0]
        for lp, r in beams:
            if lp < best - 4.0:
                continue
            key = (r, w)
            cost = -lp + 1.0      # +1: generated, not observed
            if key not in entries or entries[key][0] > cost:
                if key not in entries:
                    added += 1
                entries[key] = [cost, 0, "dict"]
    log(f"dictionary words {len(vocab)}, generated entries {added}")

    with open(PRUNE["out"], "w", encoding="utf-8") as f:
        f.write("#latin\tkhmer\tcost\tcount\tsource\n")
        for (l, k), (cost, c, src) in sorted(entries.items()):
            f.write(f"{l}\t{k}\t{cost:.4f}\t{c}\t{src}\n")
    stats["entries"] = len(entries)
    stats["latin_keys"] = len({l for l, _ in entries})
    stats["khmer_forms"] = len({k for _, k in entries})
    if PRUNE["out"] == f"{OUT}/lexicon.tsv":
        json.dump(stats, open(f"{OUT}/align_stats.json", "w"), indent=1)
    log("lexicon entries", stats)


if __name__ == "__main__":
    main()
