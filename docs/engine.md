# Engine: how it works and how to rebuild it

The Python engine (`engine/`) and the data pipeline (`pipeline/`) that build the lexicon and
language model. The native engine used by the Mac keyboard is a port of this; see
[`engine-rs/README.md`](../engine-rs/README.md). The original design notes are in [design.md](design.md).

## Architecture

```
keystroke ─► Lattice (engine/lattice.py) ─► Decoder (engine/decoder.py) ─► candidate bar
                 │  lexicon trie                 │  beam search over lattice nodes
                 │  (engine/trie.py)             │  scored by syllable 4-gram LM (engine/lm.py)
                 ▼                               ▼
          Latin text normalized by engine/normalizer.py
```

* **Normalization** (`engine/normalizer.py`): removes zero-width characters, unifies variant
  spellings (្ដ->្ត, ឲ->ឱ, composed split vowels), puts marks in canonical order, and splits text
  into Khmer syllables.
* **Lexicon** (`pipeline/build_lexicon.py`, `pipeline/align.py`): each Khmer syllable in ~1.78M
  romanized sentence pairs is aligned to a Latin piece with hard EM, starting from a rule-based
  romanization prior. This yields `syllable -> spellings` and `typed word -> Khmer` tables with
  cost `-log P(latin | khmer)`. Rare spellings are kept (a pair seen once stays if it is at least
  0.5% of that key's readings): 1.0M entries. Word pairs from Chhunneng and khmer-engine are
  added, and 38k dictionary words are romanized through the syllable table.
* **Language model** (`pipeline/train_lm.py`, `engine/lm.py`): interpolated Kneser-Ney 4-gram over
  syllables, trained with an in-house numpy trainer on the Panhapich corpus (4.9M lines, 190M
  syllables) plus the chat-like Khmer side of the samdei train configs (1.14M lines, counted 3
  times). Latin words map to `<lat>` and numbers to `<num>`.
* **Lattice** (`engine/lattice.py`): built incrementally per keystroke, with exact keys, loose
  phonetic keys (penalized), numbers, punctuation (`.` -> `។`), raw Latin passthrough (capitalized
  words get a bonus, since Shift means literal), and completions at the end of the buffer.
* **Decoder** (`engine/decoder.py`): beam of 10 per node, recombined on LM state; each key scores
  only the edges into the new node. The candidate bar shows the top 3 full conversions plus prefix
  words for piece-by-piece commit.
* **Web playground** (`web/`): FastAPI server that keeps one decoder loaded, plus a single-page
  editor with a floating candidate bar.


## Setup

Python 3.8 or later.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Build the data

1. Download the sources into `data/raw/<owner>__<name>/`:

   | Source | Used for |
   |---|---|
   | `Panhapich/khmer-text-corpus` (HF dataset) | language model |
   | `samdei/samdei-type-finetuning-data` (HF dataset) | romanized sentence pairs for alignment, dev split for tuning |
   | `samdei/samdei-type-bench` (HF dataset) | evaluation |
   | `seanghay/khmer-dictionary-44k` (HF dataset) | dictionary words |
   | `Chhunneng/khmer-text-transliteration` | word pairs |
   | `pheasaKhmer/khmer-engine` (GitHub) | word pairs and dictionary |
   | `netra-ai-lab/AkaraAlpha` | dictionary words |
   | `muyleanging/Akkhara-Sing-Khmer` (gated HF dataset, CC BY-SA 4.0, by Ing Muyleang) | extra Khmer text for the language model |

   ```bash
   hf download samdei/samdei-type-bench --repo-type dataset --local-dir data/raw/samdei__samdei-type-bench
   ```

2. Build the LM, the lexicon and the decoder weights, then evaluate:

   ```bash
   .venv/bin/python -m pipeline.prep_nlm --procs 64 && .venv/bin/python -m pipeline.prep_nlm --indomain
   .venv/bin/python -m pipeline.prep_nlm --indomain --akkhara --name indomain_akk
   .venv/bin/python -m pipeline.train_lm --procs 64 --extra data/processed/nlm/indomain_akk.txt --extra-times 3
   .venv/bin/python -m pipeline.build_lexicon --procs 96 --counts-cache data/processed/align_counts.pkl
   .venv/bin/python -m pipeline.tune                       # dev-split weight search -> decoder_params.json
   .venv/bin/python -m pipeline.evaluate                   # samdei-type-bench -> results/
   ```

   `prep_nlm --indomain` writes the in-domain text (bench and dev sentences removed); `--akkhara`
   adds the Akkhara-Sing-Khmer Khmer sentences (train, validation and real_posts splits, same filter). `train_lm`
   takes ~4 min. `build_lexicon` takes ~20 min for the EM alignment; with `--counts-cache` it
   keeps the alignment counts, so later runs only re-prune (~1 min). Outputs land in
   `data/processed/`: `lm.npz` (486 MB), `lexicon.tsv`, `syllables.tsv`, `latin_words.tsv`,
   `decoder_params.json`.

## Command line and web playground

Command line:

```bash
.venv/bin/python -m engine.decoder knhomjongtovphsar            # candidates for one input
.venv/bin/python -m engine.decoder --keystrokes kyomtvsalarien  # candidate bar after every key
.venv/bin/python -m engine.decoder -i                           # type lines on stdin
```

Loading takes about 35 s and 6.4 GB of RAM (the LM and lexicon are held in Python dicts).

Web app:

```bash
.venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8765
```

Then open http://localhost:8765 (use `ssh -N -L 8765:localhost:8765 <server>` if it runs remotely).
Keys: `1`-`9` pick a candidate (a word candidate commits that word and keeps the rest of the
buffer), `Space`/`Enter` commit candidate 1, `Esc` cancels, arrows move the selection.


## Python engine results

[samdei-type-bench](https://huggingface.co/datasets/samdei/samdei-type-bench), 2,094 items, the
bench card's metric. Weights were tuned on the samdei dev split only, and bench sentences were
removed from all training pairs. Latency is one keystroke (lattice push + full candidate bar) on
one CPU core.

| Input | CER | Exact | Top-5 exact | p50 ms/key | p95 ms/key |
|---|---|---|---|---|---|
| as typed (spaces kept) | 0.064 | 27.7% | 29.3% | 1.2 | 2.6 |
| spaces removed | 0.068 | 26.9% | 28.8% | 2.2 | 3.4 |
| as typed, + neural reranker (GPU) | 0.062 | 28.3% | 29.4% | 6.3 | 10.6 |
| spaces removed, + neural reranker (GPU) | 0.065 | 27.8% | 29.2% | 9.5 | 15.4 |

| Input length (chars) | <=40 | 41-80 | 81-132 | >132 |
|---|---|---|---|---|
| CER, spaces removed | 0.071 | 0.067 | 0.060 | 0.088 |

History (spaced / spaceless CER): Phase 1 0.072 / 0.076; Phase 3 reranker 0.071 / 0.074;
Phase 4 candidate generation ([candidates.md](candidates.md)) 0.064 / 0.068, with reranker 0.062 / 0.065.

Reference points from the bench card: Samdei Type Base v4.0 0.036, Mini v4.0 0.045,
Akkhara-mini (6-word pieces) 0.061, Akkhara-mini whole input 0.154, AkaraAlpha 0.280.
The seq2seq models are more accurate on short phrases; Sarsay's aim is an interactive IME
(top-K candidates, per-keystroke updates, piece-by-piece commit, no length limit).
Full numbers: [`results/bench_report.json`](../results/bench_report.json) and
[`results/bench_rerank_report.json`](../results/bench_rerank_report.json).

## Known gaps

* Khmer spellings of place names typed in English (`Phnom Penh` -> ភ្នំពេញ).
* Rare words are sometimes split into the wrong syllables.
* Occasional single-key spikes up to ~0.3 s when the LM cache is reset.
* The LM file is 467 MB; the Rust engine uses a quantized export (see `engine-rs/README.md`).
* Most remaining errors are Khmer the engine can build but ranks second (spelling variants such as
  ចម្រៀង / ចំរៀង, homophones); see [candidates.md](candidates.md).
