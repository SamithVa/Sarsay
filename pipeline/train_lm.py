"""Segment the Khmer corpus into syllables and train an interpolated Kneser-Ney n-gram LM.

  python -m pipeline.train_lm [--order 4] [--procs 64] [--max-lines 0]
  python -m pipeline.train_lm --extra data/processed/nlm/indomain.txt --extra-times 3

--extra adds an in-domain text file (the chat-like samdei Khmer from pipeline.prep_nlm
--indomain, bench / dev sentences removed), counted --extra-times times.

Units are Khmer syllables (engine.normalizer.syllables), so any Khmer string the
lattice proposes can be scored the same way no matter how it was segmented.
Latin words map to <lat>, numbers to <num>.  A syllable 4-gram spans roughly a
word bigram-to-trigram.

Output: data/processed/lm.npz  (vocab, per-order sorted keys, logp, backoff)
"""
import argparse
import os
import re
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

from engine.normalizer import normalize_khmer, syllables

CORPUS = "data/raw/Panhapich__khmer-text-corpus/all_text.txt"
OUT = "data/processed/lm.npz"
UNK, BOS, EOS = 0, 1, 2
SPECIAL = ["<unk>", "<s>", "</s>", "<lat>", "<num>"]
BITS = 16
VOCAB = None
ORDER = 4

_NUM = re.compile(r"^[0-9០-៩]")
_LAT = re.compile(r"^[A-Za-z]")


def lm_token(s):
    if _LAT.match(s):
        return "<lat>"
    if _NUM.match(s):
        return "<num>"
    return s


def tokenize(line):
    line = line.strip()
    if not line:
        return []
    return [lm_token(s) for s in syllables(normalize_khmer(line))]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _count_syl(lines):
    c = Counter()
    for l in lines:
        c.update(tokenize(l))
    return c


def _ngrams(lines):
    seqs = []
    for l in lines:
        t = tokenize(l)
        if t:
            seqs.append([BOS] + [VOCAB.get(x, UNK) for x in t] + [EOS])
    res = []
    for k in range(1, ORDER + 1):
        allk = []
        for s in seqs:
            if len(s) < k:
                continue
            a = np.asarray(s, dtype=np.uint64)
            key = np.zeros(len(s) - k + 1, dtype=np.uint64)
            for m in range(k):
                key = (key << np.uint64(BITS)) | a[m:len(s) - k + 1 + m]
            allk.append(key)
        if allk:
            u, c = np.unique(np.concatenate(allk), return_counts=True)
        else:
            u, c = np.zeros(0, np.uint64), np.zeros(0, np.int64)
        res.append((u, c.astype(np.int64)))
    return res


def merge(parts):
    keys = np.concatenate([p[0] for p in parts])
    cnts = np.concatenate([p[1] for p in parts])
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv, weights=cnts).astype(np.int64)


EXTRA, EXTRA_TIMES = "", 0


def read_chunks(n_max, size=5000):
    buf = []
    with open(CORPUS, encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if n_max and i >= n_max:
                break
            buf.append(line)
            if len(buf) == size:
                yield buf; buf = []
    for _ in range(EXTRA_TIMES if EXTRA else 0):
        with open(EXTRA, encoding="utf-8") as f:
            for line in f:
                buf.append(line)
                if len(buf) == size:
                    yield buf; buf = []
    if buf:
        yield buf


_LATW = re.compile(r"[A-Za-z]+")


def _count_latin(lines):
    c = Counter()
    for l in lines:
        c.update(w.lower() for w in _LATW.findall(l))
    return c


def latin_words(procs, max_lines, min_count=3, out="data/processed/latin_words.tsv"):
    """P(word | <lat>): how often each Latin word shows up inside Khmer text."""
    total = Counter()
    with Pool(procs) as pool:
        for c in pool.imap_unordered(_count_latin, read_chunks(max_lines)):
            total.update(c)
    path = out
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"#total\t{sum(total.values())}\n")
        for w, c in total.most_common():
            if c < min_count:
                break
            f.write(f"{w}\t{c}\n")
    log("latin words", len(total), "->", path)


def main():
    global VOCAB, ORDER, OUT, EXTRA, EXTRA_TIMES
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--max-lines", type=int, default=0)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--prune", type=int, nargs="*", default=[0, 0, 1, 1],
                    help="drop n-grams of order i with raw count <= prune[i-1]")
    ap.add_argument("--latin-only", action="store_true", help="only (re)count Latin words")
    ap.add_argument("--extra", default="", help="in-domain text file added to the corpus")
    ap.add_argument("--extra-times", type=int, default=1)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    ORDER = args.order
    OUT, EXTRA, EXTRA_TIMES = args.out, args.extra, args.extra_times
    latin_words(args.procs, args.max_lines, out=OUT.replace("lm", "latin_words", 1).replace(".npz", ".tsv"))
    if args.latin_only:
        return
    assert ORDER * BITS <= 64

    log("pass 1: syllable counts")
    total = Counter()
    with Pool(args.procs) as pool:
        for c in pool.imap_unordered(_count_syl, read_chunks(args.max_lines)):
            total.update(c)
    vocab = SPECIAL + [s for s, c in total.most_common((1 << BITS) - len(SPECIAL)) if c >= args.min_count and s not in SPECIAL]
    VOCAB = {s: i for i, s in enumerate(vocab)}
    ntok = sum(total.values())
    log(f"tokens {ntok}, types {len(total)}, vocab {len(vocab)}, "
        f"oov rate {1 - sum(total[s] for s in vocab if s in total) / ntok:.4f}")

    log("pass 2: n-gram counts")
    parts = [[] for _ in range(ORDER)]
    with Pool(args.procs) as pool:
        for i, res in enumerate(pool.imap_unordered(_ngrams, read_chunks(args.max_lines))):
            for k in range(ORDER):
                parts[k].append(res[k])
            if len(parts[0]) % 50 == 0:   # keep memory flat
                for k in range(ORDER):
                    parts[k] = [merge(parts[k])]
    raw = [merge(p) for p in parts]
    for k in range(ORDER):
        log(f"order {k + 1}: {len(raw[k][0])} n-grams")

    # ---------------- Kneser-Ney
    def mask(k):
        return np.uint64((1 << (BITS * k)) - 1)

    adj = []
    for k in range(1, ORDER + 1):
        keys, c = raw[k - 1]
        if k == ORDER:
            adj.append(c.astype(np.float64)); continue
        hk = raw[k][0]
        suf = hk & mask(k)
        su, sc = np.unique(suf, return_counts=True)
        a = np.zeros(len(keys), np.float64)
        idx = np.searchsorted(keys, su)
        a[idx] = sc
        first = keys >> np.uint64(BITS * (k - 1))
        starts_bos = first == BOS
        a[starts_bos] = c[starts_bos]
        a[a == 0] = c[a == 0]   # safety
        adj.append(a)

    V = len(vocab)
    logp, bows = [], []
    prev_p = None
    for k in range(1, ORDER + 1):
        keys = raw[k - 1][0]
        a = adj[k - 1]
        n1 = (a == 1).sum(); n2 = (a == 2).sum()
        D = n1 / (n1 + 2 * n2) if n1 + n2 else 0.5
        if k == 1:
            A = a.sum(); nz = (a > 0).sum()
            p = np.maximum(a - D, 0) / A + (D * nz / A) / V
            bow_keys, bow_vals = None, None
        else:
            ctx = keys >> np.uint64(BITS)
            cu, inv = np.unique(ctx, return_inverse=True)
            A = np.bincount(inv, weights=a)
            N1 = np.bincount(inv)
            gamma = D * N1 / A
            suf = keys & mask(k - 1)
            pk = raw[k - 2][0]
            j = np.searchsorted(pk, suf)
            assert (pk[j] == suf).all()
            p = np.maximum(a - D, 0) / A[inv] + gamma[inv] * prev_p[j]
            bow_keys, bow_vals = cu, np.log(gamma)
        log(f"order {k}: D={D:.3f}")
        prev_p = p
        logp.append(np.log(p).astype(np.float32))
        bows.append((bow_keys, bow_vals))

    out = {"vocab": np.array(vocab, dtype=object), "order": np.int64(ORDER)}
    for k in range(1, ORDER + 1):
        keys, c = raw[k - 1]
        keep = c > (args.prune[k - 1] if k - 1 < len(args.prune) else 0)
        if k == 1:
            keep[:] = True
        out[f"keys{k}"] = keys[keep]
        out[f"logp{k}"] = logp[k - 1][keep]
        log(f"order {k}: kept {keep.sum()}")
        if k >= 2:
            bk, bv = bows[k - 1]          # contexts of order k-1
            out[f"bowkeys{k - 1}"] = bk
            out[f"bow{k - 1}"] = bv.astype(np.float32)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, **out)
    log("saved", OUT, f"{os.path.getsize(OUT) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
