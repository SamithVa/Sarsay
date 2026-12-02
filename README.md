# Sarsay: Khmer phonetic input (pinyin-style IME)

Type Khmer the way you text it, in Latin letters and without spaces, and pick the Khmer
sentence from a live candidate bar:

```
knhomjongtovphsar   ->   ខ្ញុំចង់ទៅផ្សារ
```

Sarsay is a lattice + language-model input method, the same design as Chinese pinyin IMEs:
a lexicon trie turns every keystroke into a word lattice, and a syllable n-gram LM ranks paths
through it with beam search. It runs in pure Python on one CPU core at about 2 ms per keystroke,
handles inputs of any length, accepts informal spelling variants (`knhom`, `khnhom`, `kyom`),
and passes English words through (`otmeanwifite` -> `អត់មានwifiទេ`).

The full design is in [`PROJECT_SPEC.md`](PROJECT_SPEC.md).

## Results

[samdei-type-bench](https://huggingface.co/datasets/samdei/samdei-type-bench), 2,094 items, the
bench card's metric. Weights were tuned on the samdei dev split only, and bench sentences were
removed from all training pairs. Latency is one keystroke (lattice push + full candidate bar) on
one CPU core.

| Input | CER | Exact | Top-5 exact | p50 ms/key | p95 ms/key |
|---|---|---|---|---|---|
| as typed (spaces kept) | 0.072 | 25.1% | 26.8% | 1.1 | 2.1 |
| spaces removed | 0.076 | 24.7% | 26.9% | 1.8 | 2.6 |

| Input length (chars) | <=40 | 41-80 | 81-132 | >132 |
|---|---|---|---|---|
| CER, spaces removed | 0.082 | 0.074 | 0.067 | 0.103 |

Reference points from the bench card: Samdei Type Base v4.0 0.036, Mini v4.0 0.045,
Akkhara-mini (6-word pieces) 0.061, Akkhara-mini whole input 0.154, AkaraAlpha 0.280.
The seq2seq models are more accurate on short phrases; Sarsay's aim is an interactive IME
(top-K candidates, per-keystroke updates, piece-by-piece commit, no length limit).
Full numbers: [`results/bench_report.json`](results/bench_report.json).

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
  cost `-log P(latin | khmer)`. Word pairs from Chhunneng and khmer-engine are added, and 38k
  dictionary words are romanized through the syllable table.
* **Language model** (`pipeline/train_lm.py`, `engine/lm.py`): interpolated Kneser-Ney 4-gram over
  syllables, trained with an in-house numpy trainer on the Panhapich corpus (4.9M lines, 190M
  syllables). Latin words map to `<lat>` and numbers to `<num>`.
* **Lattice** (`engine/lattice.py`): built incrementally per keystroke, with exact keys, loose
  phonetic keys (penalized), numbers, punctuation (`.` -> `។`), raw Latin passthrough (capitalized
  words get a bonus, since Shift means literal), and completions at the end of the buffer.
* **Decoder** (`engine/decoder.py`): beam of 10 per node, recombined on LM state; each key scores
  only the edges into the new node. The candidate bar shows the top 3 full conversions plus prefix
  words for piece-by-piece commit.
* **Web playground** (`web/`): FastAPI server that keeps one decoder loaded, plus a single-page
  editor with a floating candidate bar.

## Repository layout

```
engine/        normalizer, trie, lattice, LM, decoder (also a CLI)
pipeline/      align, build_lexicon, train_lm, tune, evaluate
web/           app.py (FastAPI) + static/index.html
data/raw/      downloaded datasets (not tracked)
data/processed/ built lexicon and LM (not tracked except small JSON configs)
results/       bench_report.json (prediction dumps are not tracked)
```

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

   ```bash
   hf download samdei/samdei-type-bench --repo-type dataset --local-dir data/raw/samdei__samdei-type-bench
   ```

2. Build the LM, the lexicon and the decoder weights, then evaluate:

   ```bash
   .venv/bin/python -m pipeline.train_lm --procs 64        # ~3 min: syllable 4-gram LM + Latin word counts
   .venv/bin/python -m pipeline.build_lexicon --procs 96   # ~20 min: EM alignment over 1.78M pairs
   .venv/bin/python -m pipeline.tune                       # dev-split weight search -> decoder_params.json
   .venv/bin/python -m pipeline.evaluate                   # samdei-type-bench -> results/
   ```

   Outputs land in `data/processed/`: `lm.npz` (391 MB), `lexicon.tsv`, `syllables.tsv`,
   `latin_words.tsv`, `decoder_params.json`.

## Use it

Command line:

```bash
.venv/bin/python -m engine.decoder knhomjongtovphsar            # candidates for one input
.venv/bin/python -m engine.decoder --keystrokes kyomtvsalarien  # candidate bar after every key
.venv/bin/python -m engine.decoder -i                           # type lines on stdin
```

Loading takes about 25 s and 4.8 GB of RAM (the LM is held in Python dicts).

Web app:

```bash
.venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8765
```

Then open http://localhost:8765 (use `ssh -N -L 8765:localhost:8765 <server>` if it runs remotely).
Keys: `1`-`9` pick a candidate (a word candidate commits that word and keeps the rest of the
buffer), `Space`/`Enter` commit candidate 1, `Esc` cancels, arrows move the selection.

## Known gaps

* Khmer spellings of place names typed in English (`Phnom Penh` -> ភ្នំពេញ).
* Rare words are sometimes split into the wrong syllables.
* Occasional single-key spikes up to ~0.2 s when the LM cache is reset.
* The LM file is 391 MB; a quantized build for devices is planned.
* A neural reranker for the top-K sentences is in progress.
