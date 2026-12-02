"""Beam search over the word lattice + candidate ranker (spec 5.4, 5.5), and a CLI.

  Score(W) = sum_k  lm_w * log P_LM(w_k | history)  -  lam_v * cost(w_k)  -  lam_s

cost is -log P(latin | khmer) from the lexicon (plus loose / prefix / passthrough
penalties).  Beams for nodes 0..N-1 are kept between keystrokes, so a keystroke
only scores edges that end at the new node.

  python -m engine.decoder knhomjongtovphsar
  python -m engine.decoder --keystrokes knhomjongtov
  python -m engine.decoder -i            # type lines, see candidates
  python -m engine.decoder --rerank base_ft --device cuda knhomjongtovphsar   # + neural reranker
"""
import argparse
import gc
import json
import os
import sys
import time
from collections import namedtuple

from engine.lattice import Lattice
from engine.lm import NgramLM, BOS, EOS, LAT
from engine.trie import LexiconTrie

Hyp = namedtuple("Hyp", "score state prev entry")

DEFAULTS = dict(beam=10, lm_w=1.0, lam_v=1.0, lam_s=1.5, pass_cost=3.0, pass_char=2.0,
                loose_penalty=2.5, lat_penalty=0.0, prefix_penalty=1.5, cap_bonus=3.0,
                rr_k=20, rr_w=0.0, rr_a=0.0, rr_beam=10, loose_level=1, loose_per_key=3, loose_always=0,
                prefix_char=0.3)

PARAMS_FILE = "data/processed/decoder_params.json"   # written by pipeline.tune
if os.path.exists(PARAMS_FILE):
    DEFAULTS.update(json.load(open(PARAMS_FILE)))
DEFAULTS["beam"] = int(DEFAULTS["beam"])

EXTRA_WORDS_FILE = "data/raw/pheasaKhmer__khmer-engine/src/khmer_engine/data/english.txt"


def load_extra_words(path=EXTRA_WORDS_FILE):
    words = []
    try:
        for line in open(path, encoding="utf-8"):
            w = line.strip()
            if w and not w.startswith("#"):
                words.append((w.lower(), 0.5))
    except FileNotFoundError:
        pass
    return words


class Decoder:
    def __init__(self, lm=None, trie=None, **params):
        self.p = dict(DEFAULTS, **params)
        self.lm = lm or NgramLM()
        self.trie = trie or LexiconTrie(self.lm, loose_penalty=self.p["loose_penalty"], lat_penalty=self.p["lat_penalty"],
                                        loose_level=int(self.p["loose_level"]),
                                        loose_per_key=int(self.p["loose_per_key"]),
                                        extra_words=load_extra_words())
        self.lat = Lattice(self.trie, self.lm, pass_cost=self.p["pass_cost"], pass_char=self.p["pass_char"],
                           cap_bonus=self.p["cap_bonus"],
                           loose_always=bool(self.p["loose_always"]))
        self.reranker = None          # engine.nlm.CharLM, see set_reranker / rerank
        self.beam = self.p["beam"]
        self.reset()
        # millions of long-lived lexicon/LM objects: keep them out of cyclic GC
        # passes, which otherwise stall a keystroke for hundreds of ms
        gc.collect()
        gc.freeze()

    # ---------------------------------------------------------------- state
    def reset(self):
        self.lat.reset()
        self.beams = [[Hyp(0.0, (BOS,), None, None)]]

    def set_text(self, s):
        self.reset()
        for ch in s:
            self.push(ch)

    def push(self, ch):
        self.lat.push(ch)
        self.beams.append(self._expand(self.lat.edges_in[-1]))

    def pop(self):
        if len(self.lat):
            self.lat.pop(); self.beams.pop()

    # ---------------------------------------------------------------- search
    def _expand(self, edges, extra=()):
        p = self.p
        lm_w, lam_v, lam_s = p["lm_w"], p["lam_v"], p["lam_s"]
        best = {}
        advance = self.lm.advance
        for i, e in edges:
            src = self.beams[i]
            seg = lam_v * e.cost + (lam_s if e.toks else 0.0)
            for h in src:
                if e.toks:
                    lp, st = advance(h.state, e.toks)
                else:
                    lp, st = 0.0, h.state
                sc = h.score + lm_w * lp - seg
                key = (st, e.khmer) if not e.toks else st
                old = best.get(key)
                if old is None or sc > old.score:
                    best[key] = Hyp(sc, st, h, e)
        for h in extra:
            old = best.get(h.state)
            if old is None or h.score > old.score:
                best[h.state] = h
        out = sorted(best.values(), key=lambda h: -h.score)
        return out[:self.beam]

    # ---------------------------------------------------------------- output
    @staticmethod
    def path(h):
        ents = []
        while h is not None and h.entry is not None:
            ents.append(h.entry); h = h.prev
        return ents[::-1]

    @staticmethod
    def render(ents):
        out = ""
        prev_latin = False
        for e in ents:
            t = e.khmer
            if not t:
                continue
            latin = t[0].isascii() and t[0].isalnum()
            if out and (latin or prev_latin) and not out.endswith(" "):
                out += " "
            out += t
            prev_latin = latin
        return out

    def nbest(self, k, eos=True, with_prefix=True):
        """Top-k distinct full-buffer conversions as (text, score, ngram_logp)."""
        if not len(self.lat):
            return []
        hyps = self.beams[-1]
        if with_prefix:
            pe = self.lat.prefix_edges(self.p["prefix_penalty"], prefix_char=self.p["prefix_char"])
            if pe:
                hyps = self._expand(pe, extra=hyps)
        scored = []
        for h in hyps:
            sc = h.score + (self.p["lm_w"] * self.lm.score(h.state, EOS) if eos else 0.0)
            scored.append((sc, h))
        scored.sort(key=lambda x: -x[0])
        seen, out = set(), []
        for sc, h in scored:
            ents = self.path(h)
            t = self.render(ents)
            if t not in seen:
                seen.add(t)
                toks = tuple(x for e in ents for x in e.toks)
                lp, st = self.lm.advance((BOS,), toks)
                if eos:
                    lp += self.lm.score(st, EOS)
                out.append((t, sc, lp))
            if len(out) == k:
                break
        return out

    def rerank(self, nb, context=""):
        """Rescore an nbest() list with the neural LM:
        score = decoder score - rr_a * ngram logp + rr_w * neural logp."""
        if not nb:
            return []
        nl = self.reranker.score([t for t, _, _ in nb], context)
        w, a = self.p["rr_w"], self.p["rr_a"]
        res = [(t, sc - a * lp + w * x) for (t, sc, lp), x in zip(nb, nl)]
        res.sort(key=lambda r: -r[1])
        return res

    def full_candidates(self, n=3, eos=True, with_prefix=True, context="", rerank=True):
        """Top-n distinct full-buffer conversions as (text, score); reranked when a
        neural LM is attached (set_reranker) and rerank is true."""
        if self.reranker is not None and rerank:
            return self.rerank(self.nbest(max(n, self.p["rr_k"]), eos, with_prefix), context)[:n]
        return [(t, sc) for t, sc, _ in self.nbest(n, eos, with_prefix)]

    def set_reranker(self, lm):
        """Attach (or detach with None) the neural reranker.  With one attached the
        search keeps rr_beam hypotheses per node so the top-K list is longer;
        call reset() / set_text() afterwards."""
        self.reranker = lm
        self.beam = int(self.p.get("rr_beam", self.p["beam"])) if lm is not None else self.p["beam"]

    def prefix_candidates(self, n=6, exclude=()):
        """Word / phrase candidates that start at node 0 (commit piece by piece).
        Returns (khmer, chars_consumed, score), longest spans first."""
        cands = {}
        for j in range(1, len(self.beams)):
            for i, e in self.lat.edges_in[j]:
                if i == 0 and e.khmer and e.kind != "pass":
                    sc = self.lm.advance((BOS,), e.toks)[0] - self.p["lam_v"] * e.cost
                    if e.khmer not in cands or cands[e.khmer][1] < j or \
                            (cands[e.khmer][1] == j and cands[e.khmer][2] < sc):
                        cands[e.khmer] = (e.khmer, j, sc)
        res = [c for c in cands.values() if c[0] not in exclude]
        res.sort(key=lambda c: (-c[1], -c[2]))
        return res[:n]

    def candidates(self, n_full=3, n_prefix=6, context=""):
        full = self.full_candidates(n_full, context=context)
        pref = self.prefix_candidates(n_prefix, exclude={t for t, _ in full})
        return [(t, len(self.lat)) for t, _ in full] + [(t, j) for t, j, _ in pref]

    def commit(self, k):
        """Commit candidate k (0-based); keep the uncommitted Latin tail in the buffer."""
        cands = self.candidates()
        text, used = cands[k]
        rest = self.lat.text[used:]
        self.set_text(rest)
        return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*")
    ap.add_argument("-i", "--interactive", action="store_true")
    ap.add_argument("--keystrokes", action="store_true", help="show candidates after every key")
    ap.add_argument("--rerank", default="", help="neural reranker, data/processed/nlm/<name>.pt")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.time()
    dec = Decoder()
    if args.rerank:
        from engine.nlm import CharLM
        dec.set_reranker(CharLM.load(f"data/processed/nlm/{args.rerank}.pt", device=args.device))
    print(f"loaded in {time.time() - t0:.1f}s  ({len(dec.trie.exact)} keys, LM vocab {len(dec.lm.vocab)})",
          file=sys.stderr)

    def show(s):
        dec.reset()
        times = []
        for ch in s:
            t = time.perf_counter()
            dec.push(ch)
            cands = dec.candidates()
            times.append((time.perf_counter() - t) * 1000)
            if args.keystrokes:
                print(f"{dec.lat.text:<24} " + "  ".join(f"{k + 1}.{c}" for k, (c, _) in enumerate(cands[:5])))
        print(f"\n{s}")
        for k, (c, used) in enumerate(dec.candidates()):
            tail = "" if used == len(s) else f"   (+ '{s[used:]}' stays)"
            print(f"  {k + 1}. {c}{tail}")
        if times:
            times.sort()
            print(f"  per-key ms: mean {sum(times) / len(times):.2f}  max {times[-1]:.2f}")

    for s in args.text:
        show(s)
    if args.interactive:
        for line in sys.stdin:
            line = line.rstrip("\n")
            if line:
                show(line)


if __name__ == "__main__":
    main()
