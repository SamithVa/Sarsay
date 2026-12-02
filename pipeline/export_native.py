"""Export the decoder to the compact binary model that the native engine (engine-rs/) loads.

  python -m pipeline.export_native --tag full --theta 0 --qbits 0       # unpruned float LM (parity check)
  python -m pipeline.export_native --tag p3e8 --theta 3e-8 --qbits 8    # pruned + 8-bit quantized

Steps:
  1. LM: optional relative-entropy pruning (Stolcke-style: drop n-gram (h, w) when
     P(h) * p(w|h) * [log p(w|h) - log(bow(h) p(w|h'))] < theta), keeping every prefix of a
     kept n-gram so the model stays a trie, then backoff weights are renormalized.
     Optional quantization: per-order quantile binning of logp and backoff (2^qbits levels).
  2. Lexicon: the Python LexiconTrie is built against that LM (so per-key candidate order
     matches what the native engine sees) and serialized: front-coded sorted key tables
     for exact keys, loose keys and Latin words; candidate items as syllable-token
     sequences (the Khmer text is rebuilt from the vocab) with raw text only when needed.
  3. data/processed/native/sarsay_<tag>.bin, plus lm_<tag>.npz and latin_words_<tag>.tsv so
     the Python engine can be evaluated on the same LM (KH_LM=... python -m pipeline.evaluate).

File layout (little-endian): b"SRSYMDL1", u32 section count, then per section a 24-byte
name (NUL padded), u64 offset, u64 byte length; sections start 8-byte aligned.
"""
import argparse
import bisect
import json
import os
import struct
import time

import numpy as np

from engine import lm as lm_mod
from engine.lattice import PUNCT

BITS = lm_mod.BITS
OUT_DIR = "data/processed/native"
SRC_LM = "data/processed/lm.npz"
SRC_LATIN = "data/processed/latin_words.tsv"
BLOCK = 16                    # keys per front-coding block
COST_SCALE = 512.0            # lexicon costs stored as u16 / 512
PARAM_KEYS = ["beam", "lm_w", "lam_v", "lam_s", "pass_cost", "pass_char", "loose_penalty", "lat_penalty",
              "prefix_penalty", "cap_bonus", "loose_level", "loose_per_key", "loose_always"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mask(k):
    return np.uint64((1 << (BITS * k)) - 1) if k < 4 else np.uint64(0xFFFFFFFFFFFFFFFF)


def find(keys, q):
    idx = np.searchsorted(keys, q)
    idx = np.minimum(idx, len(keys) - 1)
    found = keys[idx] == q if len(keys) else np.zeros(len(q), bool)
    return found, idx


# ------------------------------------------------------------------ LM
class Arrays:
    """keys[k], logp[k] for k = 1..order; bk[k], bw[k] backoff for contexts of order k < order."""

    def __init__(self, order):
        self.order = order
        self.keys, self.logp, self.bk, self.bw = {}, {}, {}, {}

    def logprob(self, h, w, n):
        """Vectorized backoff log p(w | h), h = n packed words (same as NgramLM.score, minus UNK penalty)."""
        res = np.zeros(len(w))
        acc = np.zeros(len(w))
        done = np.zeros(len(w), bool)
        for j in range(n, -1, -1):
            hj = h & mask(j) if j else np.zeros_like(h)
            q = (hj << np.uint64(BITS)) | w if j else w
            f, i = find(self.keys[j + 1], q)
            upd = f & ~done
            res[upd] = acc[upd] + self.logp[j + 1][i[upd]]
            done |= f
            if j and j in self.bk:
                bf, bi = find(self.bk[j], hj)
                add = bf & ~done
                acc[add] += self.bw[j][bi[add]]
        return res


def load_lm(path):
    z = np.load(path, allow_pickle=True)
    order = int(z["order"])
    A = Arrays(order)
    for k in range(1, order + 1):
        A.keys[k] = z[f"keys{k}"]
        A.logp[k] = z[f"logp{k}"].astype(np.float64)
        if k < order:
            A.bk[k] = z[f"bowkeys{k}"]
            A.bw[k] = z[f"bow{k}"].astype(np.float64)
    return list(z["vocab"]), A


def prune(A, theta):
    """Relative-entropy pruning, top order first; prefixes of kept n-grams are always kept."""
    order = A.order
    keep = {1: np.ones(len(A.keys[1]), bool)}
    forced = None
    for k in range(order, 1, -1):
        keys = A.keys[k]
        h = keys >> np.uint64(BITS)
        w = keys & np.uint64(0xFFFF)
        # log P(h): chain of the stored probabilities of h's prefixes
        logph = np.zeros(len(keys))
        for j in range(1, k):
            pre = keys >> np.uint64(BITS * (k - j))
            f, i = find(A.keys[j], pre)
            logph += np.where(f, A.logp[j][i], -30.0)
        # backoff estimate: bow(h) + log p(w | h')
        bf, bi = find(A.bk[k - 1], h)
        bow = np.where(bf, A.bw[k - 1][bi], 0.0)
        lower = A.logprob(h & mask(k - 2), w, k - 2) if k > 2 else A.logp[1][w.astype(np.int64)]
        lp = A.logp[k]
        crit = np.exp(logph + lp) * (lp - (bow + lower))
        kp = crit >= theta
        if forced is not None:
            kp |= forced
        keep[k] = kp
        # prefixes of the kept n-grams must stay
        f, i = find(A.keys[k - 1], h[kp])
        assert f.all(), "prefix of an n-gram missing from the lower order"
        forced = np.zeros(len(A.keys[k - 1]), bool)
        forced[i] = True
        log(f"  order {k}: kept {kp.sum():,} / {len(keys):,}")
    B = Arrays(order)
    for k in range(1, order + 1):
        B.keys[k] = A.keys[k][keep[k]]
        B.logp[k] = A.logp[k][keep[k]]
    return B


def renorm_bows(B, A):
    """Backoff weights that make every context sum to one again after pruning.
    Bottom-up, so the lower-order estimate already uses the pruned model."""
    for j in range(1, B.order):
        child = B.keys[j + 1]
        h = child >> np.uint64(BITS)
        w = child & np.uint64(0xFFFF)
        p_hi = np.exp(B.logp[j + 1])
        if j == 1:
            p_lo = np.exp(B.logp[1][w.astype(np.int64)])
        else:
            p_lo = np.exp(B.logprob(h & mask(j - 1), w, j - 1))
        ctx, inv = np.unique(h, return_inverse=True)
        s_hi = np.bincount(inv, weights=p_hi)
        s_lo = np.bincount(inv, weights=p_lo)
        num = np.maximum(1.0 - s_hi, 1e-9)
        den = np.maximum(1.0 - s_lo, 1e-9)
        B.bk[j] = ctx
        B.bw[j] = np.log(num / den)
    return B


def keep_bows(B, A):
    """Unpruned: keep the trained backoff weights, restricted to contexts that are n-grams
    (the trie only has nodes for those; others back off with weight 0 anyway in the
    trie lookup, so drop them here too for an exact Python reference)."""
    for j in range(1, B.order):
        f, i = find(A.bk[j], B.keys[j])
        B.bk[j] = B.keys[j][f]
        B.bw[j] = A.bw[j][i[f]]
    return B


def quantize(x, bits, zero=False):
    """Quantile binning -> (codes, centers). zero=True reserves code 0 for exactly 0.0."""
    n = 1 << bits
    if zero:
        n -= 1
    if len(x) == 0:
        return np.zeros(0, np.uint16), np.zeros(1, np.float32)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n + 1)[1:-1]))
    codes = np.searchsorted(edges, x, side="right")
    centers = np.zeros(len(edges) + 1)
    s = np.bincount(codes, weights=x, minlength=len(centers))
    c = np.bincount(codes, minlength=len(centers))
    centers = np.where(c > 0, s / np.maximum(c, 1), 0.0)
    if zero:
        codes = codes + 1
        centers = np.concatenate([[0.0], centers])
    return codes.astype(np.uint16), centers.astype(np.float32)


def write_npz(B, vocab, path):
    out = {"vocab": np.array(vocab, dtype=object), "order": np.int64(B.order)}
    for k in range(1, B.order + 1):
        out[f"keys{k}"] = B.keys[k]
        out[f"logp{k}"] = B.logp[k].astype(np.float32)
        if k < B.order:
            out[f"bowkeys{k}"] = B.bk[k]
            out[f"bow{k}"] = B.bw[k].astype(np.float32)
    np.savez(path, **out)


# ------------------------------------------------------------------ binary writer
class Writer:
    def __init__(self):
        self.sections = []

    def add(self, name, data):
        if isinstance(data, np.ndarray):
            data = np.ascontiguousarray(data).tobytes()
        elif isinstance(data, str):
            data = data.encode("utf-8")
        self.sections.append((name, bytes(data)))

    def save(self, path):
        head = 8 + 4 + 40 * len(self.sections)
        off = (head + 7) & ~7
        table, blobs = [], []
        for name, data in self.sections:
            nb = name.encode()
            assert len(nb) < 24, name
            table.append(nb.ljust(24, b"\0") + struct.pack("<QQ", off, len(data)))
            pad = (-len(data)) % 8
            blobs.append(data + b"\0" * pad)
            off += len(data) + pad
        with open(path, "wb") as f:
            f.write(b"SRSYMDL1" + struct.pack("<I", len(self.sections)) + b"".join(table))
            f.write(b"\0" * (((head + 7) & ~7) - head))
            for b in blobs:
                f.write(b)

    def sizes(self):
        return {n: len(d) for n, d in self.sections}


def string_table(W, name, keys):
    """Sorted byte keys, front-coded in blocks of BLOCK. Sections <name>.blk (u32 block offsets,
    plus the end) and <name>.dat (per key: u8 shared, u8 suffix len, suffix bytes)."""
    keys = [k.encode("utf-8") for k in keys]
    assert keys == sorted(keys)
    dat, blk = bytearray(), []
    prev = b""
    for i, k in enumerate(keys):
        if i % BLOCK == 0:
            blk.append(len(dat)); prev = b""
        s = 0
        while s < min(len(prev), len(k), 255) and prev[s] == k[s]:
            s += 1
        suf = k[s:]
        assert len(suf) < 256
        dat += bytes([s, len(suf)]) + suf
        prev = k
    blk.append(len(dat))
    W.add(f"{name}.blk", np.array(blk, np.uint32))
    W.add(f"{name}.dat", dat)


def export(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    vocab, A = load_lm(SRC_LM)
    log(f"LM loaded: order {A.order}, " + ", ".join(f"{len(A.keys[k]):,}" for k in range(1, A.order + 1)))
    assert (A.keys[1] == np.arange(len(vocab), dtype=np.uint64)).all()
    if args.order < A.order:          # drop the top orders
        for k in range(args.order + 1, A.order + 1):
            A.keys.pop(k); A.logp.pop(k)
        A.bk.pop(args.order, None); A.bw.pop(args.order, None)
        A.order = args.order
    if args.theta > 0 or args.order < 4:
        B = renorm_bows(prune(A, args.theta), A)
    else:
        B = keep_bows(prune(A, -np.inf), A)
    if args.qbits:
        Q = Arrays(B.order)
        qinfo = {}
        for k in range(1, B.order + 1):
            Q.keys[k] = B.keys[k]
            bits = 16 if k == 1 else args.qbits
            c, cen = quantize(B.logp[k], bits)
            Q.logp[k] = cen[c].astype(np.float64)
            qinfo[f"p{k}"] = (c, cen)
            if k < B.order:
                Q.bk[k] = B.bk[k]
                c, cen = quantize(B.bw[k], bits, zero=True)
                Q.bw[k] = cen[c].astype(np.float64)
                qinfo[f"b{k}"] = (c, cen)
        B = Q
    else:
        qinfo = None
    log("LM sizes: " + ", ".join(f"{len(B.keys[k]):,}" for k in range(1, B.order + 1)))

    # Latin word counts (optionally pruned)
    lat_counts, lat_total = {}, 1
    for line in open(SRC_LATIN, encoding="utf-8"):
        w, c = line.rstrip("\n").split("\t")
        if w == "#total":
            lat_total = int(c)
        elif int(c) >= args.latin_min:
            lat_counts[w] = int(c)
    lm_path = f"{OUT_DIR}/lm_{args.tag}.npz"
    latin_path = f"{OUT_DIR}/latin_words_{args.tag}.tsv"
    write_npz(B, vocab, lm_path)
    with open(latin_path, "w", encoding="utf-8") as f:
        f.write(f"#total\t{lat_total}\n")
        for w, c in sorted(lat_counts.items(), key=lambda x: -x[1]):
            f.write(f"{w}\t{c}\n")
    log(f"wrote {lm_path}")

    # Python engine on this LM -> lexicon trie with the same candidate order
    from engine.decoder import Decoder, DEFAULTS
    from engine.lm import NgramLM
    params = dict(DEFAULTS)
    if args.params:
        params.update(json.load(open(args.params)))
    params = {k: params[k] for k in PARAM_KEYS}
    for k in ("beam", "loose_level", "loose_per_key", "loose_always"):
        params[k] = int(params[k])
    lm = NgramLM(lm_path, latin_path)
    dec = Decoder(lm=lm, **params)
    trie = dec.trie
    log(f"trie: {len(trie.exact):,} keys, {len(trie.loose):,} loose keys, maxlen {trie.maxlen}")

    W = Writer()
    meta = dict(params, order=B.order, vocab=len(vocab), lat_total=lat_total, maxlen=trie.maxlen,
                block=BLOCK, cost_scale=COST_SCALE, prefix_m=4, tag=args.tag, theta=args.theta,
                qbits=args.qbits, unk_penalty=lm_mod.UNK_PENALTY)
    W.add("params", "".join(f"{k}={v}\n" for k, v in meta.items()))

    # vocab
    vb = [s.encode("utf-8") for s in vocab]
    W.add("vocab.off", np.cumsum([0] + [len(b) for b in vb]).astype(np.uint32))
    W.add("vocab.dat", b"".join(vb))

    # LM trie: order-k node n has children [child[n], child[n+1]) in order k+1
    for k in range(1, B.order + 1):
        keys = B.keys[k]
        if k > 1:
            W.add(f"lm{k}.w", (keys & np.uint64(0xFFFF)).astype(np.uint16))
        if qinfo:
            c, cen = qinfo[f"p{k}"]
            W.add(f"lm{k}.p", c.astype(np.uint16 if k == 1 else np.uint8))
            W.add(f"lm{k}.pc", cen)
        else:
            W.add(f"lm{k}.p", B.logp[k].astype(np.float32))
        if k < B.order:
            f, i = find(B.bk[k], keys)
            if qinfo:
                c, cen = qinfo[f"b{k}"]
                codes = np.zeros(len(keys), np.uint16)
                codes[f] = c[i[f]]
                W.add(f"lm{k}.b", codes.astype(np.uint16 if k == 1 else np.uint8))
                W.add(f"lm{k}.bc", cen)
            else:
                bw = np.zeros(len(keys), np.float32)
                bw[f] = B.bw[k][i[f]]
                W.add(f"lm{k}.b", bw)
            parent = B.keys[k + 1] >> np.uint64(BITS)
            W.add(f"lm{k}.c", np.concatenate([np.searchsorted(parent, keys, side="left"),
                                              [len(parent)]]).astype(np.uint32))

    # candidate items: unique Khmer outputs
    item_ids, item_bytes, item_off = {}, bytearray(), [0]
    special = {lm_mod.UNK, lm_mod.LAT, lm_mod.NUM}

    def item(e):
        key = (e.khmer, e.toks)
        i = item_ids.get(key)
        if i is not None:
            return i
        rebuilt = "".join(vocab[t] for t in e.toks if t not in special)
        raw = not (rebuilt == e.khmer and not (set(e.toks) & special))
        assert len(e.toks) < 256
        b = bytes([len(e.toks), int(raw)]) + struct.pack(f"<{len(e.toks)}H", *e.toks)
        if raw:
            kb = e.khmer.encode("utf-8")
            b += struct.pack("<H", len(kb)) + kb
        item_bytes.extend(b)
        item_off.append(len(item_bytes))
        i = item_ids[key] = len(item_ids)
        return i

    def cost16(c):
        v = int(round(c * COST_SCALE))
        assert 0 <= v < 65536, c
        return v

    def entry_lists(name, table):
        keys = sorted(table)
        string_table(W, name, keys)
        off, items, costs = [0], [], []
        for k in keys:
            for e in table[k]:
                items.append(item(e)); costs.append(cost16(e.cost))
            off.append(len(items))
        cnt = np.diff(np.array(off))
        assert cnt.max() < 256 and len(item_ids) < (1 << 24)
        W.add(f"{name}.n", cnt.astype(np.uint8))            # entries per key (offsets rebuilt on load)
        W.add(f"{name}.i", np.array(items, np.uint32).view(np.uint8).reshape(-1, 4)[:, :3].copy())  # u24
        W.add(f"{name}.c", np.array(costs, np.uint16))
        return keys

    ex_keys = entry_lists("ex", trie.exact)
    entry_lists("lo", trie.loose)
    # completion order: (best_st, key) descending, best_st = unigram-ish score of the key's
    # best entry; stored as a rank so ties break exactly like the Python heap
    best = []
    for k in ex_keys:
        e = trie.exact[k][0]
        best.append((lm.advance((), e.toks)[0] - e.cost, k))
    order = sorted(range(len(best)), key=lambda i: best[i], reverse=True)
    rank = np.zeros(len(best), np.uint32)
    rank[order] = np.arange(len(best), dtype=np.uint32)   # 0 = best
    W.add("ex.rank", rank)
    # check the completions the native engine will compute against the Python table
    idx = {k: i for i, k in enumerate(ex_keys)}
    bad = 0
    for n, (p, lst) in enumerate(trie.completions.items()):
        if n % 50 != 0:
            continue
        a = bisect.bisect_left(ex_keys, p)
        b = bisect.bisect_left(ex_keys, p + "\x7f")
        cand = [i for i in range(a, b) if ex_keys[i] != p]
        cand.sort(key=lambda i: rank[i])
        if [ex_keys[i] for i in cand[:4]] != [e.key for e in lst]:
            bad += 1
    log(f"completion check: {bad} mismatches in {len(trie.completions) // 50} sampled prefixes")
    # big prefixes: precomputed top-4 so a keystroke never scans thousands of keys
    big = {}
    for p, lst in trie.completions.items():
        a = bisect.bisect_left(ex_keys, p)
        b = bisect.bisect_left(ex_keys, p + "\x7f")
        if b - a > args.scan_max:
            big[p] = [idx[e.key] for e in lst]
    bkeys = sorted(big)
    string_table(W, "cp", bkeys)
    W.add("cp.k", np.array([big[p] + [0xFFFFFFFF] * (4 - len(big[p])) for p in bkeys], np.uint32).reshape(-1))
    W.add("items.o", np.array(item_off, np.uint32))
    W.add("items.dat", item_bytes)

    # Latin words
    lw = sorted(lat_counts)
    string_table(W, "lw", lw)
    W.add("lw.c", np.array([lat_counts[w] for w in lw], np.uint32))

    # punctuation edges
    lines = []
    for ch, outs in PUNCT.items():
        for out, cost in outs:
            toks = lm.token_ids(out) if out else ()
            lines.append(f"{ch}\t{out}\t{cost}\t{','.join(map(str, toks))}")
    W.add("punct", "\n".join(lines) + "\n")

    path = f"{OUT_DIR}/sarsay_{args.tag}.bin"
    W.save(path)
    sizes = W.sizes()
    groups = {}
    for n, s in sizes.items():
        g = n.split(".")[0]
        g = "lm" if g.startswith("lm") else g
        groups[g] = groups.get(g, 0) + s
    log(f"wrote {path}: {os.path.getsize(path) / 1e6:.1f} MB  " +
        "  ".join(f"{g} {s / 1e6:.1f}" for g, s in sorted(groups.items(), key=lambda x: -x[1])))
    info = dict(tag=args.tag, theta=args.theta, qbits=args.qbits, order=B.order, latin_min=args.latin_min,
                ngrams=[int(len(B.keys[k])) for k in range(1, B.order + 1)],
                bytes=os.path.getsize(path), sections=groups, items=len(item_ids), big_prefixes=len(bkeys),
                params=params, seconds=round(time.time() - t0))
    with open(f"{OUT_DIR}/sarsay_{args.tag}.json", "w") as f:
        json.dump(info, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--theta", type=float, default=0.0, help="pruning threshold (0 = keep all)")
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--qbits", type=int, default=8, help="LM quantization bits (0 = float32)")
    ap.add_argument("--latin-min", type=int, default=1, help="drop Latin words seen fewer times")
    ap.add_argument("--scan-max", type=int, default=64, help="prefixes covering more keys get a stored top-4")
    ap.add_argument("--params", default="", help="decoder params JSON (default: engine defaults + decoder_params.json)")
    export(ap.parse_args())


if __name__ == "__main__":
    main()
