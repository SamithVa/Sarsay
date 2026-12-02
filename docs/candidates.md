# Candidate generation (Phase 4)

How the error analysis was done and what improved the candidates. Bench and dev numbers are CER
with the card's metric; dev means the samdei dev split, the only data used for tuning.

`pipeline/diagnose.py` sorts every dev error by cause: it searches the lattice for a path that
spells the reference, and if there is one compares its score with the 1-best; if there is none it
finds where every partial path stops and checks the lexicon there.

```bash
.venv/bin/python -m pipeline.diagnose --n 3000 --procs 32     # results/diagnose_dev.json + examples
```

Share of dev CER (3,000 dev items, spaceless input, no reranker):

| Cause | Before | After |
|---|---|---|
| reference reachable, but another path scores higher | 0.042 | 0.037 |
| typed spelling not in the lexicon | 0.030 | 0.019 |
| right Khmer cut by the per-key top-12 | 0.005 | 0.003 |
| Khmer word not in the lexicon | 0.004 | 0.004 |
| numbers, Latin words, other | 0.004 | 0.004 |
| punctuation in the reference that was not typed | 0.002 | 0.002 |
| beam search lost a better path | 0.001 | 0.001 |
| total | 0.088 | 0.069 |

What changed, each step checked on 3,000 dev items (mean of spaced and spaceless CER):

| Step | dev CER |
|---|---|
| Phase 3 setup | 0.0867 |
| n-gram LM also trained on the chat-like samdei Khmer (x3; x1 0.0782, x5 0.0787, x10 0.0797) | 0.0780 |
| wider loose phonetic keys (`--set loose_level=2/3`, `loose_always=1`): not adopted, at best 0.0776 | 0.0780 |
| keep rare mined spellings (`--min-count 1 --min-p 0 --min-q 0.005`, 467k -> 1.0M entries) | 0.0699 |
| re-tuned decoder weights (`pipeline.tune --n 1500`, measured on its 1,500-item sample) | 0.0690 |

The in-domain text is the same 1.14M lines as the reranker's fine-tuning set, with every line
equal to or sharing a 24-character window with a bench or dev sentence removed. Add-alpha smoothing
of the spelling costs (`--alpha`) was tried and gave under 0.001, so it stays off.

Fixes to junk the looser lexicon exposed (`knhom` gave ខ្ញុំin, `kyom` gave ខ្ញុំប្រាកដ):
token pairs that glue Khmer to a Latin word are dropped; pairs seen once are decoded but never
offered as end-of-buffer predictions; each predicted, not yet typed letter costs `prefix_char` (0.3).

Bench, 2,094 items:

| Input | Phase 1 | Phase 4 | Phase 3 + reranker | Phase 4 + reranker | top-10 oracle |
|---|---|---|---|---|---|
| as typed | 0.0721 | 0.0640 | 0.0706 | 0.0617 | 0.0577 |
| spaces removed | 0.0761 | 0.0680 | 0.0741 | 0.0649 | 0.0602 |

Reranker weights re-tuned on dev for the new decoder: `rr_w` 0.6, `rr_a` 0.25, `rr_k` 10, `rr_beam` 40.
Latency (200 bench items, per keystroke, p50 / p95 ms): no reranker 1.2 / 2.6 spaced and
2.2 / 3.4 spaceless; with the reranker on the 4090 6.3 / 10.6 and 9.5 / 15.4.
