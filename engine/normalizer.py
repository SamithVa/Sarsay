"""Khmer Unicode normalization, syllable splitting, and Latin key normalization.

Khmer text is normalized before anything is counted, so visually identical
spellings share one lexicon entry and one LM token:
  * zero-width characters removed, NBSP -> space
  * legacy / duplicate code points mapped (U+17A3 -> អ, ឲ -> ឱ, ្ដ -> ្ត)
  * split vowels composed (េ+ា -> ោ, េ+ី -> ើ)
  * marks inside each cluster put in canonical order:
    base, robat, subscripts (coeng-ro last), shifters, vowel, signs
"""
import re
import unicodedata

KH_CONS = "ក-អ"
KH_INDEP = "ឣ-ឳ"
COENG = "្"
ROBAT = "៌"
SHIFTERS = "៉៊"
DEP_VOWELS = "".join(chr(c) for c in range(0x17B6, 0x17C6))  # ា..ៅ
SIGNS = "ំះៈ់៍៎៏័៑៓៝"

_ZW = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_SIMPLE = {
    "ឣ": "អ",          # deprecated independent vowel -> អ
    "ឤ": "អា",    # deprecated -> អា
    "ឲ": "ឱ",          # ឲ -> ឱ
    " ": " ",
    "឴": "", "឵": "",  # inherent-vowel invisibles
}
_PAIRS = [
    (COENG + "ដ", COENG + "ត"),   # ្ដ -> ្ត (both spellings used in the wild)
    ("េា", "ោ"),             # េ + ា -> ោ
    ("េី", "ើ"),             # េ + ី -> ើ
]

_CLUSTER_RE = re.compile(
    "([%s%s])((?:%s[%s])|[%s%s%s%s%s])*" % (KH_CONS, KH_INDEP, COENG, KH_CONS,
                                           ROBAT, SHIFTERS, DEP_VOWELS, SIGNS, COENG))


def _order_cluster(m):
    s = m.group(0)
    if len(s) <= 2:
        return s
    base, rest = s[0], s[1:]
    robat, subs, shift, vow, signs = [], [], [], [], []
    i = 0
    while i < len(rest):
        ch = rest[i]
        if ch == COENG and i + 1 < len(rest) and "ក" <= rest[i + 1] <= "អ":
            subs.append(rest[i:i + 2]); i += 2; continue
        if ch == ROBAT: robat.append(ch)
        elif ch in SHIFTERS: shift.append(ch)
        elif ch in DEP_VOWELS: vow.append(ch)
        elif ch != COENG: signs.append(ch)
        i += 1
    subs.sort(key=lambda x: x[1] == "រ")   # coeng-ro goes last
    dedup = lambda xs: list(dict.fromkeys(xs))
    return base + "".join(robat) + "".join(subs) + "".join(dedup(shift)) + \
        "".join(dedup(vow)[:1] + dedup(vow)[1:]) + "".join(dedup(signs))


def normalize_khmer(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_ZW)
    for a, b in _SIMPLE.items():
        text = text.replace(a, b)
    for a, b in _PAIRS:
        text = text.replace(a, b)
    text = _CLUSTER_RE.sub(_order_cluster, text)
    return re.sub(r"[ \t]+", " ", text).strip()


# ---------------------------------------------------------------- syllables
# A cluster is a base letter plus its subscripts and marks.  Syllables merge a
# following "final" cluster: one with bantoc/toandakhiat, or a bare consonant
# after an open cluster that already carries a vowel (ការ, បាន, ចង់).
_FINAL_MARKS = set("់៍៎៏")      # ់ ៍ ៎ ៏
_CLOSING = set("\u17C6\u17C7\u17CE\u17CF")           # ំ ះ ៎ ៏ already close a syllable
_TOKEN_RE = re.compile(
    r"[%s%s](?:%s[%s]|[%s%s%s%s])*|[០-៩]+|[0-9]+(?:[.,:][0-9]+)*|[A-Za-z]+(?:['’][A-Za-z]+)?|\S"
    % (KH_CONS, KH_INDEP, COENG, KH_CONS, ROBAT, SHIFTERS, DEP_VOWELS, SIGNS))


def _is_khmer_cluster(c):
    return "ក" <= c[0] <= "ឳ"


def _kind(tok):
    """bare: lone consonant; sub: consonant+subscripts, no vowel; final: bantoc-type
    cluster without vowel; open/closed: has a vowel (closed if ំ or ះ)."""
    if not _is_khmer_cluster(tok):
        return "other"
    marks = tok[1:]
    if not marks:
        return "bare" if tok <= "\u17A2" else "open"
    if not any(ch in DEP_VOWELS for ch in marks):
        if "\u17CB" in marks:
            return "final"            # bantoc: closes the syllable it joins
        if "\u17CD" in marks:
            return "silent"           # ៍ toandakhiat: silent letter, always joins

    if any(ch in _CLOSING for ch in marks):
        return "closed"
    if any(ch in DEP_VOWELS or ch in SIGNS or ch in SHIFTERS for ch in marks):
        return "open"
    if "\u17D2\u179A" in marks:
        return "onset"                # ប្រ, ស្រ ... : coeng-ro clusters start syllables
    return "sub"


def syllables(text: str):
    """Split (normalized) text into Khmer syllables and non-Khmer tokens.
    Spaces are dropped; Latin words, numbers and punctuation are single tokens."""
    toks = _TOKEN_RE.findall(text)
    kinds = [_kind(t) for t in toks]
    out, closed = [], True
    for i, (tok, k) in enumerate(zip(toks, kinds)):
        prev_kh = bool(out) and _is_khmer_cluster(out[-1])
        nxt = kinds[i + 1] if i + 1 < len(toks) else None
        # a subscript coda (វត្ត, សង្ឃ, ទិត្យ) follows an inherent or short vowel only
        short_prev = prev_kh and not any(ch in DEP_VOWELS and ch not in "\u17B7\u17BB" for ch in out[-1][1:])
        if k == "silent" and prev_kh:
            out[-1] += tok; closed = True; continue
        if k == "final" and prev_kh:
            out[-1] += tok; closed = True; continue
        if k == "sub" and prev_kh and not closed and short_prev:
            out[-1] += tok; closed = True; continue
        if k == "bare" and prev_kh and not closed and nxt not in ("sub", "final"):
            out[-1] += tok; closed = True; continue
        out.append(tok)
        closed = k in ("other", "closed")
    return out


# ---------------------------------------------------------------- latin keys
def latin_key(s: str) -> str:
    """Exact-index key: lowercase letters/digits only (hyphens, apostrophes dropped)."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


_LOOSE = [("kh", "k"), ("ph", "p"), ("th", "t"), ("ch", "j"), ("gn", "nh"), ("ny", "nh"),
          ("oo", "u"), ("ou", "u"), ("ea", "e"), ("ei", "i"), ("ey", "i"), ("ee", "i"),
          ("ae", "e"), ("ay", "ai"), ("w", "v"), ("c", "k"), ("q", "k"), ("g", "k"), ("z", "s"),
          ("x", "s")]


# level 2: more of the spellings people invent for the same sound
_LOOSE2 = [("y", "i"), ("gh", "k"), ("dh", "d"), ("bh", "b"), ("ue", "u"), ("ua", "u"), ("uo", "u"), ("oa", "o"),
           ("oe", "e"), ("eu", "e"), ("ia", "e"), ("ie", "e"), ("ai", "e"), ("ao", "o"), ("au", "o")]
_R_AFTER_VOWEL = re.compile(r"(?<=[aeiou])r(?![aeiou])")
_H_AFTER_VOWEL = re.compile(r"(?<=[aeiou])h(?![aeiou])")


def loose_key(s: str, level: int = 1) -> str:
    """Phonetically collapsed key for the fallback index (spec 5.2).
    level 2 also merges vowel digraphs, drops r / h after a vowel (kar = ka, ah = a);
    level 3 also reduces every vowel run to one vowel (chom = cham)."""
    s = latin_key(s)
    s = re.sub(r"(.)\1+", r"\1", s)
    if level >= 2:
        for x, y in _LOOSE2:
            s = s.replace(x, y)
        s = _R_AFTER_VOWEL.sub("", s)
        s = _H_AFTER_VOWEL.sub("", s)
    for x, y in _LOOSE:
        s = s.replace(x, y)
    if level >= 3:                      # consonant skeleton: every vowel run -> a
        s = re.sub(r"[aeiou]+", "a", s)
    return re.sub(r"(.)\1+", r"\1", s)
