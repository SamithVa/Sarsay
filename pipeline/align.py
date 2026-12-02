"""Syllable-level alignment of romanized Khmer sentences with their Khmer script.

Each Khmer syllable emits one Latin piece (possibly empty, never crossing a space).
The emission model P(piece | syllable) starts from a hand-written romanization
prior and is re-estimated with hard EM (Viterbi alignment, re-count, repeat).
The final alignments give two tables for the lexicon:
  * syllable table: syllable -> latin piece counts
  * token table:    typed latin word -> khmer syllable sequence counts
"""
import math
import re
from collections import Counter
from functools import lru_cache

from engine.normalizer import normalize_khmer, syllables, latin_key

# ------------------------------------------------------------------ prior
CONS = {
    "ក": ["k", "g"], "ខ": ["kh", "k"], "គ": ["k", "g", "ko"], "ឃ": ["kh", "k"], "ង": ["ng"],
    "ច": ["ch", "j", "c"], "ឆ": ["chh", "ch", "sh"], "ជ": ["ch", "j"], "ឈ": ["chh", "ch", "j"],
    "ញ": ["nh", "ny", "gn", "y"], "ដ": ["d"], "ឋ": ["th", "t"], "ឌ": ["d"], "ឍ": ["th", "t"],
    "ណ": ["n"], "ត": ["t", "d"], "ថ": ["th", "t"], "ទ": ["t", "th", "d"], "ធ": ["th", "t"],
    "ន": ["n"], "ប": ["b", "p"], "ផ": ["ph", "p"], "ព": ["p", "b", "ph"], "ភ": ["ph", "p"],
    "ម": ["m"], "យ": ["y"], "រ": ["r"], "ល": ["l"], "វ": ["v", "w"], "ស": ["s"], "ហ": ["h"],
    "ឡ": ["l"], "អ": ["", "a", "o"],
}
CODA = {
    "ក": ["k", "g", ""], "ង": ["ng", "n"], "ច": ["ch", "t", "j", "ck"], "ញ": ["nh", "n", "ny"],
    "ត": ["t", "d", ""], "ន": ["n"], "ប": ["b", "p"], "ម": ["m"], "យ": ["y", "i", ""],
    "រ": ["r", ""], "ល": ["l", ""], "វ": ["v", "w", "o", "u"], "ស": ["s", "h", ""], "ហ": ["h", ""],
    "ឡ": ["l"], "ណ": ["n"], "ដ": ["d", "t"], "ទ": ["t", "d"], "ធ": ["t", "th"], "ព": ["p", "b"],
    "ភ": ["p"], "ជ": ["ch", "j"], "គ": ["k"], "ឃ": ["k"], "ខ": ["k"], "ថ": ["t"], "ផ": ["p"],
    "ឋ": ["t"], "ឌ": ["d"], "ឍ": ["t"], "ឆ": ["ch"], "ឈ": ["ch"], "អ": [""],
}
VOWEL = {
    "": ["a", "o", "or", "ar", "", "e"],
    "ា": ["a", "ea", "ar", "aa", "ie"], "ិ": ["e", "i", "er"], "ី": ["ei", "i", "ey", "ee"],
    "ឹ": ["oe", "eu", "ue", "er", "u"], "ឺ": ["eu", "ue", "oe", "er"], "ុ": ["o", "u", "ou"],
    "ូ": ["ou", "u", "oo", "o"], "ួ": ["uo", "ou", "uor", "ua", "oa"], "ើ": ["ae", "er", "eu", "oe", "aeu"],
    "ឿ": ["oea", "eu", "ue", "eua", "oeu"], "ៀ": ["ie", "ea", "ia", "ear", "ei"],
    "េ": ["e", "ei", "ay", "ey"], "ែ": ["ae", "e", "ai"], "ៃ": ["ai", "ey", "ay", "eiy"],
    "ោ": ["ao", "o", "ou", "aor"], "ៅ": ["au", "ov", "ao", "ow", "ou"],
    "ុំ": ["om", "um", "oum"], "ំ": ["am", "um", "om"], "ាំ": ["am", "oam", "eam", "orm"],
    "ះ": ["ah", "eah", "as", "h", "a"], "ុះ": ["oh", "uh", "os"], "េះ": ["eh", "ih", "es"],
    "ោះ": ["aoh", "oh", "uoh", "as"], "ាះ": ["eah", "ah", "as"], "ៈ": ["a", "ak", "eak"],
    "ិះ": ["eh", "is"], "ែះ": ["aeh"], "ុក": ["ok"],
}
INDEP = {
    "ឥ": ["e", "ei"], "ឦ": ["ei", "i"], "ឧ": ["o", "u", "ou"], "ឩ": ["ou", "u"], "ឪ": ["ov", "euv", "ao"],
    "ឫ": ["rue", "reu", "ru"], "ឬ": ["rue", "reu", "ru"], "ឭ": ["lue", "leu"], "ឮ": ["lue", "leu"],
    "ឯ": ["ae", "e"], "ឰ": ["ai", "ay"], "ឱ": ["ao", "o", "aor"], "ឳ": ["au", "ov"],
}
KH_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
DEPV = set(chr(c) for c in range(0x17B6, 0x17C6)) | {"ំ", "ះ", "ៈ"}


def is_khmer(syl):
    return "ក" <= syl[0] <= "ឳ"


@lru_cache(maxsize=None)
def rom_candidates(syl):
    """Rough rule-based romanizations of one Khmer syllable (prior only)."""
    if not is_khmer(syl):
        return (syl.translate(KH_DIGITS).lower(),)
    chars = list(syl)
    onset, vowel, coda, i, seen_v = [], "", [], 0, False
    first = chars[0]
    while i < len(chars):
        c = chars[i]
        if c == "្" and i + 1 < len(chars):
            (coda if (seen_v or coda) else onset).append(("sub", chars[i + 1])); i += 2; continue
        if i == 0:
            onset.append(("base", c))
        elif c in DEPV:
            vowel += c; seen_v = True
        elif "ក" <= c <= "អ":
            coda.append(("base", c))
        i += 1
    if first in INDEP:
        heads = INDEP[first]
        onset = onset[1:]
    else:
        heads = [""]
    on = [""]
    for kind, c in onset:
        opts = CONS.get(c, [""])
        if kind == "sub" and c == "រ":
            opts = ["r"]
        on = [a + b for a in on for b in opts][:24]
    v = VOWEL.get(vowel)
    if v is None:
        v = [VOWEL.get(ch, [""])[0] for ch in vowel]
        v = ["".join(v)]
    if first in INDEP and not vowel:
        v = [""]
    cd = [""]
    if coda:
        cd = CODA.get(coda[0][1], [""])
    out = set()
    for h in heads:
        for a in on:
            for b in v:
                for c in cd:
                    out.add(h + a + b + c)
    return tuple(sorted(out))


def lev(a, b):
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def prior_logp(syl, piece):
    if not is_khmer(syl):
        return 0.0 if piece == rom_candidates(syl)[0] else -25.0
    if piece == "":
        return -7.0
    if not piece.isalpha():
        return -25.0
    d = min(lev(piece, c) for c in rom_candidates(syl))
    # abbreviations keep consonants: give a consonant-skeleton match a break
    skel = re.sub(r"[aeiouy]", "", piece)
    if skel and skel == piece and len(piece) <= 3:
        cs = {re.sub(r"[aeiouy]", "", c) for c in rom_candidates(syl)}
        if any(x.startswith(skel) or skel.startswith(x) and x for x in cs):
            d = min(d, 1.0)
    return -1.6 * d - 1.0


PUNCT_KH = {"។": ".", "៕": ".", "?": "?", "!": "!", ",": ",", "៖": ":", ":": ":", "(": "(", ")": ")",
            "\"": "\"", "«": "\"", "»": "\"", "-": "-", "/": "/", "%": "%", "ៗ": ""}

# ------------------------------------------------------------------ data prep
LAT_TOK = re.compile(r"[0-9]+(?:[.,:/][0-9]+)*|[a-z]+|[^\sa-z0-9]")


def prep_latin(s):
    s = s.lower().replace("’", "'")
    s = re.sub(r"(?<=[a-z])['\-](?=[a-z])", "", s)
    return LAT_TOK.findall(s)


def prep_khmer(s):
    return [x for x in syllables(normalize_khmer(s))]


# ------------------------------------------------------------------ model
class Model:
    def __init__(self, counts=None, alpha=2.0):
        self.counts = counts or Counter()       # (syl, piece) -> count
        self.tot = Counter()
        for (s, _), c in self.counts.items():
            self.tot[s] += c
        self.alpha = alpha
        self.cache = {}

    def logp(self, syl, piece):
        key = (syl, piece)
        v = self.cache.get(key)
        if v is None:
            if syl in PUNCT_KH:
                p0 = 0.0 if piece == PUNCT_KH[syl] else (-2.0 if piece == "" else -25.0)
            else:
                p0 = prior_logp(syl, piece)
            c = self.counts.get(key, 0)
            v = math.log((c + self.alpha * math.exp(p0)) / (self.tot.get(syl, 0) + self.alpha))
            self.cache[key] = v
        return v


SKIP_PUNCT = -2.5     # latin punctuation with no Khmer counterpart (commas)
SKIP_WORD = -14.0     # latin word with no Khmer counterpart
MAXP = 9


def align(model, kh, toks):
    """Viterbi alignment. Returns (score, [(syl, piece, tok_idx)]) or None."""
    S = len(kh)
    # flatten tokens into positions; each token is a run, pieces stay inside a run
    L, tid = [], []
    for t, tok in enumerate(toks):
        for ch in tok:
            L.append(ch); tid.append(t)
    N = len(L)
    starts = set()
    pos = 0
    for tok in toks:
        starts.add(pos); pos += len(tok)
    starts.add(N)
    NEG = -1e18
    best = [[NEG] * (N + 1) for _ in range(S + 1)]
    back = [[None] * (N + 1) for _ in range(S + 1)]
    best[0][0] = 0.0
    lp = model.logp
    for i in range(S + 1):
        row = best[i]
        for j in range(N + 1):
            sc = row[j]
            if sc <= NEG:
                continue
            if j < N and j in starts:
                tok = toks[tid[j]]
                end = j + len(tok)
                cost = SKIP_PUNCT if not tok[0].isalnum() else SKIP_WORD
                if sc + cost > best[i][end]:
                    best[i][end] = sc + cost; back[i][end] = (i, j, None)
            if i == S:
                continue
            syl = kh[i]
            # empty emission
            v = sc + lp(syl, "")
            if v > best[i + 1][j]:
                best[i + 1][j] = v; back[i + 1][j] = (i, j, "")
            if j == N:
                continue
            t = tid[j]
            k = j
            piece = ""
            while k < N and tid[k] == t and k - j < MAXP:
                piece += L[k]; k += 1
                v = sc + lp(syl, piece)
                if v > best[i + 1][k]:
                    best[i + 1][k] = v; back[i + 1][k] = (i, j, piece)
    if best[S][N] <= NEG:
        return None
    out, i, j = [], S, N
    while (i, j) != (0, 0):
        pi, pj, piece = back[i][j]
        if piece is not None:
            out.append((kh[pi], piece, tid[pj] if piece else -1))
        i, j = pi, pj
    out.reverse()
    return best[S][N], out


def token_entries(toks, ali):
    """Group aligned syllables by the latin token their piece came from.
    Tokens next to a syllable that emitted nothing are skipped: the empty
    emission makes their boundaries unreliable."""
    groups, order = {}, []
    bad = set()
    last = None
    for syl, piece, t in ali:
        if t < 0:
            if last is not None:
                bad.add(last)
            bad.add("next")
            continue
        if "next" in bad:
            bad.discard("next"); bad.add(t)
        if t not in groups:
            groups[t] = []; order.append(t)
        groups[t].append(syl)
        last = t
    res = []
    for t in order:
        tok = toks[t]
        if t not in bad and tok[0].isalpha():
            res.append((latin_key(tok), tuple(groups[t])))
    return res
