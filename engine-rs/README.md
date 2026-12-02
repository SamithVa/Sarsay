# sarsay-engine (Rust)

Native port of the Python engine in `engine/` (lattice + syllable 4-gram LM + beam search),
so the macOS input method runs fully offline. No dependencies; builds as a Rust library,
a static library with a C ABI (`include/sarsay.h`), and two tools.

```bash
cargo build --release
target/release/sarsay-cli model/sarsay.bin knhomjongtovphsar        # candidates + per-key time
target/release/sarsay-bench model/sarsay.bin bench_nospace.tsv pred.tsv
cargo test --release
```

C API: `sarsay_open(path, err, err_len)`, `sarsay_decode(engine, buffer, context, &out)`
(returns up to 9 candidates: 3 full conversions, then prefix words with the number of
buffer characters they cover), `sarsay_reset`, `sarsay_close`. The engine keeps an
incremental decoder, so sending the whole buffer on every keystroke only redoes the
changed tail. `context` is accepted but not used yet (the Python n-gram path ignores it too).

## Model

`model/sarsay.bin` is not in git. Download the released one (21.5 MB, the `p3e7` model below):

```bash
curl -L --create-dirs -o model/sarsay.bin \
  https://github.com/SamithVa/khmer-phonetic-ime/releases/download/model-v1/sarsay.bin
shasum -a 256 model/sarsay.bin   # be9b638e43b9bd147a82a52358e8c181085f48ca959b04711e2e87ff3d07f823
```

Or build it with `pipeline/export_native.py` after building the data (see `docs/engine.md`):

```bash
# on the server, in kh-pinyin/
.venv/bin/python -m pipeline.export_native --tag p3e7 --theta 3e-7 --qbits 8
# on the Mac
scp <server>:<repo>/data/processed/native/sarsay_p3e7.bin engine-rs/model/sarsay.bin
```

The exporter prunes the 4-gram LM (relative-entropy criterion, prefixes of kept n-grams
always kept, backoff weights renormalized), quantizes log-probs and backoffs to 8 bits
(quantile bins), builds the lexicon trie against that LM, and writes one file: the LM as a
forward trie (u16 word ids, child ranges), front-coded key tables for the exact and loose
indexes and Latin words, and candidate outputs stored as syllable-token sequences.
`pipeline/score_native.py` turns `sarsay-bench` output into the bench metrics.

## Size / accuracy / latency

samdei-type-bench main set (2,094 items), same metric as `pipeline/evaluate.py`. Latency is
one keystroke (lattice push + full candidate bar) on an Apple M1, no spaces in the input.
Decoder parameters are the ones in `data/processed/decoder_params.json` at export time.
Full table: `results/native_report.json`.

| model | file MB | LM MB | 2/3/4-grams | CER spaced | CER no spaces | exact | p50 ms | p95 ms | load ms |
|---|---|---|---|---|---|---|---|---|---|
| full (float, unpruned) | 217.5 | 204.2 | 2.13M / 6.50M / 13.83M | 0.0679 | 0.0706 | 26.7% | 0.26 | 0.43 | 226 |
| q8 (unpruned) | 124.2 | 110.8 | 2.13M / 6.50M / 13.83M | 0.0677 | 0.0706 | 26.8% | 0.24 | 0.35 | 105 |
| p3e9 | 81.2 | 67.8 | 1.96M / 4.10M / 6.30M | 0.0675 | 0.0704 | 27.1% | 0.24 | 0.36 | 55 |
| p1e8 | 59.9 | 46.5 | 1.61M / 2.79M / 3.62M | 0.0680 | 0.0710 | 27.0% | 0.23 | 0.33 | 40 |
| p3e8 | 41.4 | 28.0 | 1.11M / 1.61M / 1.92M | 0.0687 | 0.0716 | 26.0% | 0.24 | 0.35 | 22 |
| p1e7 | 28.1 | 14.7 | 0.65M / 0.75M / 0.99M | 0.0699 | 0.0717 | 25.5% | 0.23 | 0.37 | 13 |
| **p3e7 (default)** | **21.5** | **8.1** | 0.33M / 0.37M / 0.64M | **0.0692** | **0.0726** | 25.5% | 0.21 | 0.30 | 20 |
| p1e6 | 17.1 | 3.7 | 0.15M / 0.16M / 0.26M | 0.0691 | 0.0759 | 23.3% | 0.20 | 0.28 | 8 |
| p1e6, 3-gram | 15.5 | 2.1 | 0.15M / 0.15M | 0.0701 | 0.0779 | 22.0% | 0.19 | 0.28 | 8 |
| p3e6 | 15.2 | 1.8 | 0.06M / 0.07M / 0.10M | 0.0779 | 0.0857 | 19.0% | 0.20 | 0.29 | 10 |

`p3e7` is the default: under the 30 MB target, within 0.002 CER of the unpruned model,
and about 10x faster per key than the Python engine (p95 2.6 ms on one server core).
Below ~17 MB accuracy drops quickly. About 13 MB of every file is the lexicon (exact and
loose indexes, Latin words), so that is the next place to shrink.

The port matches the Python engine: on the unpruned float model, top-1 output is identical
on 2,154 / 2,155 (spaced) and 2,153 / 2,155 (no spaces) bench items, and CER is the same
to four decimals (the rest differ by lexicon costs being stored as u16 / 512).
