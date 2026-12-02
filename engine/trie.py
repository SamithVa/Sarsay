"""Multi-variant lexicon index with prefix lookup (spec 5.1, 5.2).

The trie is stored flat: `exact` maps a full Latin key to its Khmer entries and
`completions` maps every key prefix to its best few completions, which is what a
trie walk plus subtree top-M would give, with O(1) lookups from Python.
A second index keyed by `loose_key` serves unseen spellings at a penalty.
"""
import heapq
import os
from collections import defaultdict, namedtuple

from engine.normalizer import loose_key, latin_key

Entry = namedtuple("Entry", "khmer cost toks key kind")   # kind: lex | loose | prefix


class LexiconTrie:
    def __init__(self, lm, path=None, top_k=12, prefix_m=4,
                 loose_penalty=2.5, lat_penalty=3.0, extra_words=(), loose_level=1, loose_per_key=3):
        self.lm = lm
        self.loose_level = loose_level
        path = path or os.environ.get("KH_LEX", "data/processed/lexicon.tsv")   # KH_LEX: experiments
        raw = defaultdict(list)
        no_predict = set()
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                key, khmer, cost, count, src = line.rstrip("\n").split("\t")
                if not key or not khmer:
                    continue
                cost = float(cost)
                if src == "pair" and int(count) < 2:
                    no_predict.add((key, khmer))   # seen once: decode it, but never predict it
                if khmer[0].isascii():
                    # Latin kept as typed (English words, brands): only the word itself
                    if latin_key(khmer) != key:
                        continue
                    cost += lat_penalty - lm.lat_logp(key)
                raw[key].append((khmer, cost))
        for w, cost in extra_words:
            raw[w].append((w, cost + lat_penalty - lm.lat_logp(w)))
        self.exact = {}
        self.static = {}
        prefix_heaps = defaultdict(list)
        loose = defaultdict(list)
        self.maxlen = 0
        tokcache = {}
        for key, items in raw.items():
            ents = []
            for khmer, cost in items:
                toks = tokcache.get(khmer)
                if toks is None:
                    toks = tokcache[khmer] = lm.token_ids(khmer)
                if not toks:
                    continue
                st = lm.advance((), toks)[0] - cost
                ents.append((st, Entry(khmer, cost, toks, key, "lex")))
            ents.sort(key=lambda x: -x[0])
            ents = ents[:top_k]
            if not ents:
                continue
            self.exact[key] = [e for _, e in ents]
            self.maxlen = max(self.maxlen, len(key))
            pred = [(st, e) for st, e in ents if (key, e.khmer) not in no_predict]
            if not pred:
                continue
            best_st, best = pred[0]
            for n in range(1, len(key)):
                h = prefix_heaps[key[:n]]
                item = (best_st, key, best)
                if len(h) < prefix_m:
                    heapq.heappush(h, item)
                elif item > h[0]:
                    heapq.heapreplace(h, item)
            lk = loose_key(key, loose_level)
            for st, e in ents[:loose_per_key]:
                loose[lk].append((st - loose_penalty, e._replace(cost=e.cost + loose_penalty, kind="loose")))
        self.completions = {p: [e for _, _, e in sorted(h, reverse=True)] for p, h in prefix_heaps.items()}
        self.loose = {}
        for lk, items in loose.items():
            items.sort(key=lambda x: -x[0])
            seen, out = set(), []
            for _, e in items:
                if e.khmer not in seen:
                    seen.add(e.khmer); out.append(e)
            self.loose[lk] = out[:top_k]

    def is_prefix(self, s):
        return s in self.completions or s in self.exact

    def lookup(self, s):
        return self.exact.get(s, ())

    def lookup_loose(self, s):
        return self.loose.get(loose_key(s, self.loose_level), ())

    def complete(self, s):
        return self.completions.get(s, ())
