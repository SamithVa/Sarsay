"""Incremental word lattice (DAG) over a spaceless Latin buffer (spec 5.3).

Node j sits after the j-th typed character.  Each keystroke adds node N and
every edge i -> N that the new character completes:
  * exact lexicon keys          s[i:N] in the trie
  * loose phonetic matches      s[i:N] only in the loose index (penalized)
  * numbers, punctuation, space (rule edges)
  * raw Latin passthrough       heavily penalized, so the lattice never dead-ends
Edges into earlier nodes never change, which is what makes decoding incremental.
End-of-buffer prefix edges depend on N, so they are made on demand (prefix_edges).
"""
from engine.lm import LAT, NUM
from engine.trie import Entry

PUNCT = {
    ".": [("។", 0.0)], "?": [("?", 0.0)], "!": [("!", 0.0)], ",": [("", 0.2), (",", 2.5)],
    ":": [(":", 0.5), ("៖", 1.0)], ";": [(";", 1.0)], "\"": [("\"", 0.5)], "'": [("", 0.5)],
    "(": [("(", 0.0)], ")": [(")", 0.0)], "-": [("-", 0.5), ("", 1.0)], "/": [("/", 0.5)],
    "%": [("%", 0.0)], "&": [("&", 0.5)], "+": [("+", 0.5)], "@": [("@", 0.5)], "#": [("#", 0.5)],
    "$": [("$", 0.0)], "*": [("*", 0.5)], "=": [("=", 0.5)],
}
NUM_CHARS = set("0123456789")
NUM_JOIN = set(".,:/")


class Lattice:
    def __init__(self, trie, lm, pass_cost=8.0, pass_char=3.0, loose=True, max_pass=14, cap_bonus=3.0,
                 loose_always=False):
        self.loose_always = loose_always
        self.trie, self.lm = trie, lm
        self.pass_cost, self.pass_char, self.loose, self.max_pass = pass_cost, pass_char, loose, max_pass
        self.cap_bonus = cap_bonus
        self.reset()

    def reset(self):
        self.text = ""          # as typed
        self.s = ""             # lowercased
        self.edges_in = [[]]    # edges_in[j] = [(i, Entry)]

    def __len__(self):
        return len(self.s)

    def pop(self):
        if self.s:
            self.text, self.s = self.text[:-1], self.s[:-1]
            self.edges_in.pop()

    def push(self, ch):
        self.text += ch
        self.s += ch.lower()
        N = len(self.s)
        s, edges = self.s, []
        c = s[-1]
        if c == " ":
            edges.append((N - 1, Entry("", 0.0, (), " ", "space")))
        elif c in NUM_CHARS:
            i = N - 1
            while i > 0 and (s[i - 1] in NUM_CHARS or (s[i - 1] in NUM_JOIN and i > 1 and s[i - 2] in NUM_CHARS)):
                i -= 1
            edges.append((i, Entry(self.text[i:N], 0.0, (NUM,), s[i:N], "num")))
        elif c in PUNCT and not c.isalnum():
            for out, cost in PUNCT[c]:
                toks = self.lm.token_ids(out) if out else ()
                edges.append((N - 1, Entry(out, cost, toks, c, "punct")))
        if c.isalpha():
            lo = max(0, N - self.trie.maxlen)
            for i in range(N - 1, lo - 1, -1):
                sub = s[i:N]
                if not sub.isalpha():
                    break
                hits = self.trie.lookup(sub)
                for e in hits:
                    if e.khmer[0].isascii():      # Latin word: keep it as typed
                        e = e._replace(khmer=self.text[i:N])
                    edges.append((i, e))
                if self.loose and N - i >= 2 and (not hits or self.loose_always and N - i >= 3):
                    have = {e.khmer for e in hits}
                    for e in self.trie.lookup_loose(sub):
                        if e.khmer not in have:
                            edges.append((i, e))
            # raw Latin passthrough (English words, names, anything unmatched)
            for i in range(N - 1, max(-1, N - 1 - self.max_pass), -1):
                if not s[i].isalpha():
                    break
                at_word_start = i == 0 or s[i - 1] == " "
                cost = self.pass_cost - self.lm.lat_logp(s[i:N]) - (self.pass_char if at_word_start else 0.0)
                raw = self.text[i:N]
                if raw[0].isupper():   # Shift = literal Latin (names, brands)
                    if raw.isupper() or raw[1:].islower() or len(raw) == 1:
                        cost -= self.cap_bonus + (2.0 if i > 0 else 0.0)
                    else:
                        cost += 6.0    # "ITCanh": an acronym followed by more typing
                elif any(ch.isupper() for ch in raw):
                    cost += 6.0        # span runs into the next capitalized word
                edges.append((i, Entry(self.text[i:N], cost, (LAT,), s[i:N], "pass")))
        if not edges:
            edges.append((N - 1, Entry(self.text[N - 1], self.pass_cost, (LAT,), c, "pass")))
        self.edges_in.append(edges)

    def prefix_edges(self, prefix_penalty=1.5, min_len=1, prefix_char=0.0):
        """Edges i -> N that complete a partially typed key at the end of the buffer.
        Each predicted (not yet typed) letter costs prefix_char."""
        s, N, out = self.s, len(self.s), []
        if not s or not s[-1].isalpha():
            return out
        for i in range(N - 1, max(-1, N - 1 - self.trie.maxlen), -1):
            sub = s[i:N]
            if not sub.isalpha():
                break
            if len(sub) < min_len:
                continue
            for e in self.trie.complete(sub):
                extra = prefix_penalty + prefix_char * (len(e.key) - len(sub))
                out.append((i, e._replace(cost=e.cost + extra, kind="prefix")))
        return out
