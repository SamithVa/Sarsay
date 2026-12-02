"""Syllable n-gram LM lookup (backoff form of interpolated Kneser-Ney).

State is a tuple of the last (order-1) token ids.  score() is called a few
hundred times per keystroke, so lookups go through plain dicts and a memo.
"""
import math
import os

import numpy as np

from engine.normalizer import syllables

BITS = 16
UNK, BOS, EOS, LAT, NUM = 0, 1, 2, 3, 4
UNK_PENALTY = -8.0     # extra cost for a syllable the corpus never showed


class NgramLM:
    def __init__(self, path=None, latin_path=None):
        # KH_LM=data/processed/lm_x.npz swaps in another LM (its latin_words_x.tsv alongside)
        path = path or os.environ.get("KH_LM", "data/processed/lm.npz")
        latin_path = latin_path or path.replace("lm", "latin_words", 1).replace(".npz", ".tsv")
        z = np.load(path, allow_pickle=True)
        self.vocab = list(z["vocab"])
        self.ids = {s: i for i, s in enumerate(self.vocab)}
        self.order = int(z["order"])
        self.lp = [None]
        self.bow = [None]
        for k in range(1, self.order + 1):
            self.lp.append(dict(zip(z[f"keys{k}"].tolist(), z[f"logp{k}"].tolist())))
            if k < self.order:
                self.bow.append(dict(zip(z[f"bowkeys{k}"].tolist(), z[f"bow{k}"].tolist())))
        self.memo = {}
        # P(word | <lat>): which Latin word, given that a Latin word is used
        self.lat_counts, self.lat_total = {}, 1
        if os.path.exists(latin_path):
            for line in open(latin_path, encoding="utf-8"):
                w, c = line.rstrip("\n").split("\t")
                if w == "#total":
                    self.lat_total = int(c)
                else:
                    self.lat_counts[w] = int(c)

    def lat_logp(self, word):
        """log P(word | <lat>); unseen words get a floor that falls with length."""
        c = self.lat_counts.get(word.lower())
        if c:
            return math.log(c / self.lat_total)
        return math.log(1.0 / self.lat_total) - 1.5 * len(word)

    def token_ids(self, khmer):
        """Khmer string -> LM token ids (Latin words -> <lat>, numbers -> <num>)."""
        out = []
        for s in syllables(khmer):
            c = s[0]
            if c.isascii() and c.isalpha():
                out.append(LAT)
            elif c.isdigit() or "០" <= c <= "៩":
                out.append(NUM)
            else:
                out.append(self.ids.get(s, UNK))
        return tuple(out)

    def score(self, ctx, w):
        key = (ctx, w)
        v = self.memo.get(key)
        if v is not None:
            return v
        acc = UNK_PENALTY if w == UNK else 0.0
        n = len(ctx)
        for k in range(n, -1, -1):
            h = 0
            for t in ctx[n - k:]:
                h = (h << BITS) | t
            p = self.lp[k + 1].get((h << BITS) | w)
            if p is not None:
                acc += p
                break
            if k:
                acc += self.bow[k].get(h, 0.0)
        if len(self.memo) > 2_000_000:
            self.memo.clear()
        self.memo[key] = acc
        return acc

    def advance(self, ctx, toks):
        """Score a token sequence after ctx. Returns (logp, new_ctx)."""
        total = 0.0
        m = self.order - 1
        for w in toks:
            total += self.score(ctx, w)
            ctx = (ctx + (w,))[-m:]
        return total, ctx
