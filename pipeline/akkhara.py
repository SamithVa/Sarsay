"""muyleanging/Akkhara-Sing-Khmer (gated HF dataset, CC BY-SA 4.0, by Ing Muyleang).

Sentence pairs (train + validation; its own test split is not used) and the chat-spelling
lexicon, with every pair whose Khmer equals, or shares a 24-character window with, a
samdei-type-bench or samdei dev sentence removed.

  from pipeline.akkhara import sentence_pairs, word_pairs
"""
import json

RAW = "data/raw/muyleanging__Akkhara-Sing-Khmer"
SPLITS = ["data/train.jsonl", "data/validation.jsonl", "real_posts/train.jsonl"]
WIN = 24
_BAN = None


def _banned():
    global _BAN
    if _BAN is None:
        from engine.nlm import lm_text
        from pipeline import evaluate as E
        refs = [lm_text(i["khmer"]) for sp in ("bench", "dev") for i in E.load(sp, 0)]
        _BAN = (set(refs), {r[i:i + WIN] for r in refs for i in range(len(r) - WIN + 1)})
    return _BAN


def clean(khmer):
    from engine.nlm import lm_text
    exact, wins = _banned()
    t = lm_text(khmer)
    return t not in exact and not any(t[i:i + WIN] in wins for i in range(len(t) - WIN + 1))


def sentence_pairs(skip_profiles=()):
    """(latin, khmer) sentence pairs that do not overlap the bench or dev set.
    skip_profiles: e.g. ("lazy",) drops the heavily abbreviated simulated typists."""
    out = []
    for f in SPLITS:
        for line in open(f"{RAW}/{f}", encoding="utf-8"):
            r = json.loads(line)
            if r.get("profile") in skip_profiles:
                continue
            if r["input"] and r["target"] and clean(r["target"]):
                out.append((r["input"], r["target"]))
    return out


def word_pairs(manual=True, generated=True):
    """(latin, khmer) spelling pairs from the lexicon configs."""
    out = []
    if manual:
        for line in open(f"{RAW}/lexicon/manual.jsonl", encoding="utf-8"):
            r = json.loads(line)
            out.append((r["romanized"], r["khmer"]))
    if generated:
        for line in open(f"{RAW}/lexicon/generated.jsonl", encoding="utf-8"):
            r = json.loads(line)
            out.append((r["romanized"], r["khmer"]))
    return out
