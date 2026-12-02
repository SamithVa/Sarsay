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
engine-rs/     native (Rust) engine with a C API, used by the macOS IME offline
macos/         Sarsay input method for macOS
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
* The neural reranker (Phase 3 below) helps only a little; most errors come from the lexicon.

## Phase 3: neural reranker (`engine/nlm.py`, optional)

A character-level causal transformer rescores the top-K full-sentence candidates:
`score = decoder score + rr_w * log P_neural(sentence)` (the n-gram term is kept; `rr_a` can subtract
part of it, tuning chose 0). With the reranker attached the search keeps `rr_beam` = 40 hypotheses
per node instead of 10, so the top-K list is long enough. Committed text can be passed as context
(`full_candidates(..., context=...)`); the web app sends the last 120 committed characters.

```
engine/nlm.py          lm_text() normalization, GPT model, CharLM.score(cands, context)
pipeline/prep_nlm.py   corpus -> data/processed/nlm/{train,val}.bin; --indomain -> indomain.bin
pipeline/train_nlm.py  pretrain / fine-tune (--init, --mix)
pipeline/rerank.py     dump n-best lists, score, tune (dev only), eval (bench), latency
```

Models in `data/processed/nlm/`: `base_ft.pt` (25M params, d512 x 8 layers, used by default) and
`small_ft.pt` (5M, d256 x 6). Both are pretrained on Panhapich (587M chars, 24 min / 9 min on one
RTX 4090), then fine-tuned 3,000 steps on a 50/50 mix of Panhapich and the Khmer side of the
samdei-type-finetuning-data train configs (1.14M lines, chat-like text). Fine-tuning is what makes
the reranker useful: the Panhapich-only models gave dev CER 0.0842 -> 0.0824, the fine-tuned base 0.0777.
Every corpus and in-domain line that equals a bench / dev reference or shares a 24-character window
with one is dropped (34k + 3.6k lines).

```bash
.venv/bin/python -m pipeline.prep_nlm --procs 64 && .venv/bin/python -m pipeline.prep_nlm --indomain
CUDA_VISIBLE_DEVICES=4 .venv/bin/python -m pipeline.train_nlm --name base
CUDA_VISIBLE_DEVICES=4 .venv/bin/python -m pipeline.train_nlm --name base_ft --init base --mix 0.5 \
    --steps 3000 --lr 3e-4 --warmup 100 --eval-every 500
.venv/bin/python -m pipeline.rerank dump --split dev --beam 40 && .venv/bin/python -m pipeline.rerank dump --split bench --beam 40
CUDA_VISIBLE_DEVICES=4 .venv/bin/python -m pipeline.rerank score --split dev --model base_ft --beam 40
.venv/bin/python -m pipeline.rerank tune --model base_ft --beam 40      # writes rr_* to decoder_params.json
CUDA_VISIBLE_DEVICES=4 .venv/bin/python -m pipeline.rerank score --split bench --model base_ft --beam 40
.venv/bin/python -m pipeline.rerank eval --model base_ft --beam 40      # results/bench_rerank_report.json
CUDA_VISIBLE_DEVICES=4 .venv/bin/python -m pipeline.rerank latency --model base_ft --device cuda --n 200
.venv/bin/python -m engine.decoder --rerank base_ft --device cuda knhomjongtovphsar
```

Tuned on 12,232 samdei dev items only: `rr_w` 1.0, `rr_a` 0, `rr_k` 20, `rr_beam` 40.

Bench results (2,094 items, card metric):

| Input | CER before | CER after | Exact before | Exact after | Top-20 oracle |
|---|---|---|---|---|---|
| as typed (spaces kept) | 0.0718 | 0.0706 | 25.1% | 26.1% | 0.0659 |
| spaces removed | 0.0755 | 0.0741 | 24.8% | 25.8% | 0.0682 |

"Before" is the same decoder at beam 40 without the reranker; against the shipped Phase 1 setup
(beam 10: 0.0721 / 0.0761) the reranked numbers are 2.1% / 2.6% lower.

`small_ft` scores the same on the bench (0.0706 / 0.0746). On the 37 bench items with dialogue
context, passing the context lowers CER from 0.2155 to 0.2076 (spaced). The gain is small because
the right answer is rarely in the candidate list when the 1-best is wrong: even a perfect reranker
of the top 20 would only reach 0.068. Most remaining errors come from the lexicon (missing or wrong
spellings, wrong syllable splits), so better candidate generation is the next lever, not ranking.

Latency per keystroke (push + candidate bar, 200 bench items):

| Setup | spaced p50 / p95 ms | spaceless p50 / p95 ms |
|---|---|---|
| no reranker (beam 10) | 1.1 / 2.0 | 1.8 / 2.6 |
| base_ft on the RTX 4090 (beam 40, K=20) | 6.7 / 10.8 | 8.9 / 12.7 |
| small_ft on CPU, 4 threads | 42 / 104 | 47 / 109 |

On CPU the reranker is too slow for every key and would need debouncing; on the GPU it fits in a frame.

Web app with the reranker (off unless `KH_RERANK` is set):

```bash
tmux new-session -d -s kh-ime "cd /data1/wanshan/llm/kh-pinyin && CUDA_VISIBLE_DEVICES=4 KH_RERANK=base_ft KH_RERANK_DEVICE=cuda .venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8765 2>&1 | tee logs/web.log"
```

## License

MIT, see [LICENSE](LICENSE).

## macOS input method

`macos/` holds Sarsay for macOS, an InputMethodKit IME that uses this engine.
See [macos/README.md](macos/README.md).
