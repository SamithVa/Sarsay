"""Prepare the character stream for the neural reranker LM (engine/nlm.py).

  python -m pipeline.prep_nlm [--procs 64]

Each corpus line goes through engine.nlm.lm_text (Khmer normalization, spaces kept
only between two Latin/digit characters, the form the decoder renders), then lines
that equal, or share any 24-character window with, a samdei-type-bench or samdei dev reference
are dropped, so the bench and the tuning split stay unseen.

Output in data/processed/nlm/: vocab.json, train.bin, val.bin (uint16 ids, lines
joined by the newline id, which doubles as BOS/EOS).

  python -m pipeline.prep_nlm --indomain

writes indomain.bin instead: the Khmer side of the samdei-type-finetuning-data train
configs (casual chat, generator, LLM-romanized, abbreviated, mined tables), deduplicated
and filtered the same way, encoded with the existing vocab.  Used for fine-tuning.
"""
import argparse
import json
import os
import random
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

from engine.nlm import lm_text
from pipeline import evaluate as E

CORPUS = "data/raw/Panhapich__khmer-text-corpus/all_text.txt"
SAMDEI = "data/raw/samdei__samdei-type-finetuning-data"
SAMDEI_TRAIN = ["casual/ft_casual_noakk", "generator/ft_v2", "llm_romanized/train_gemrom2",
                "llm_romanized/train_gemrom3", "llm_romanized/train_gemrom4", "abbreviated/ft_v2_abbr3",
                "abbreviated/train_gemrom2_abbr3", "abbreviated/train_gemrom3_abbr3",
                "abbreviated/train_gemrom4_abbr3", "mined_tables/ft_rules_chh", "mined_tables/ft_rules_chhwd"]
OUT = "data/processed/nlm"
WIN = 24
MIN_COUNT = 200
BAD = None
REFS = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def windows(s):
    return {s[i:i + WIN] for i in range(len(s) - WIN + 1)}


def _clean(lines):
    out, dropped = [], 0
    for l in lines:
        t = lm_text(l)
        if not t:
            continue
        if t in REFS or len(t) >= WIN and any(t[i:i + WIN] in BAD for i in range(len(t) - WIN + 1)):
            dropped += 1
            continue
        out.append(t)
    return out, dropped


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def main():
    global BAD, REFS
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--val-lines", type=int, default=20000)
    ap.add_argument("--indomain", action="store_true")
    ap.add_argument("--akkhara", action="store_true", help="--indomain: also the Akkhara-Sing-Khmer targets")
    ap.add_argument("--name", default="indomain", help="--indomain output name")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    refs = [it["khmer"] for it in E.load("bench", 0)] + [it["khmer"] for it in E.load("dev", 0)]
    BAD = set()
    REFS = {lm_text(r) for r in refs}
    for r in refs:
        BAD |= windows(lm_text(r))
    log(f"{len(refs)} reference sentences, {len(BAD)} banned windows")
    if args.indomain:
        import pandas as pd
        lines = set(k for f in SAMDEI_TRAIN for k in pd.read_parquet(f"{SAMDEI}/{f}.parquet").khmer)
        if args.akkhara:
            from pipeline import akkhara as AK
            lines |= {k for _, k in AK.sentence_pairs()}
        lines = sorted(lines)
    else:
        lines = open(CORPUS, encoding="utf-8").read().split("\n")
    log(f"{len(lines)} corpus lines")
    texts, dropped = [], 0
    with Pool(args.procs) as pool:
        for out, d in pool.imap(_clean, chunks(lines, 20000)):
            texts += out; dropped += d
    del lines
    log(f"kept {len(texts)} lines, dropped {dropped} overlapping the bench / dev refs")
    if args.indomain:
        texts = sorted(set(texts))
        itos = json.load(open(f"{OUT}/vocab.json"))["itos"]
        stoi = {c: i for i, c in enumerate(itos)}
        random.Random(0).shuffle(texts)
        s = "\n" + "\n".join(texts) + "\n"
        arr = np.fromiter((stoi.get(c, 1) for c in s), dtype=np.uint16, count=len(s))
        arr.tofile(f"{OUT}/{args.name}.bin")
        open(f"{OUT}/{args.name}.txt", "w", encoding="utf-8").write("\n".join(texts) + "\n")
        log(f"indomain: {len(texts)} unique lines, {len(arr)} tokens, {int((arr == 1).sum())} unk")
        return
    cnt = Counter()
    for t in texts:
        cnt.update(t)
    chars = sorted(c for c, n in cnt.items() if n >= MIN_COUNT and c != "\n")
    itos = ["\n", "<unk>"] + chars
    stoi = {c: i for i, c in enumerate(itos)}
    log(f"{sum(cnt.values())} chars, vocab {len(itos)} (count >= {MIN_COUNT})")
    random.Random(0).shuffle(texts)
    for name, part in (("val", texts[:args.val_lines]), ("train", texts[args.val_lines:])):
        s = "\n" + "\n".join(part) + "\n"
        arr = np.fromiter((stoi.get(c, 1) for c in s), dtype=np.uint16, count=len(s))
        arr.tofile(f"{OUT}/{name}.bin")
        log(f"{name}: {len(arr)} tokens")
    json.dump({"itos": itos, "dropped_lines": dropped, "kept_lines": len(texts)},
              open(f"{OUT}/vocab.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
