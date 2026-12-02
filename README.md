# Sarsay សរសេរ

**Type Khmer the way you text it.** Sarsay is a pinyin-style Khmer keyboard: type romanized
Khmer without spaces and pick the sentence from a live candidate list.

```
knhomjongtovphsar   →   ខ្ញុំចង់ទៅផ្សារ
otmeanwifite        →   អត់មានwifiទេ
```

<p align="center">
  <img src="assets/demo.gif" alt="Typing romanized Khmer in Sarsay and picking candidates" width="720">
</p>

<p align="center"><sub>Web playground. <a href="assets/demo.mp4">MP4 version</a>.</sub></p>

- **No spaces needed.** Keep typing and Sarsay segments the words for you.
- **Forgiving spelling.** `knhom`, `khnhom` and `kyom` all give ខ្ញុំ.
- **Mixes with English.** Latin words such as `wifi` pass through.
- **Fast and offline.** The Mac keyboard runs a built-in engine at about 0.3 ms per keystroke
  with a 21.5 MB model. No server and no network.

## Mac keyboard

Requirements: macOS, the Xcode Command Line Tools (`xcode-select --install`), and Rust (`cargo`).

```bash
git clone https://github.com/SamithVa/khmer-phonetic-ime.git
cd khmer-phonetic-ime
curl -L --create-dirs -o engine-rs/model/sarsay.bin \
  https://github.com/SamithVa/khmer-phonetic-ime/releases/download/model-v1/sarsay.bin
cd macos && make install
```

The model (21.5 MB) comes from the [model-v1 release](https://github.com/SamithVa/khmer-phonetic-ime/releases/tag/model-v1).
To build it yourself, see [engine-rs/README.md](engine-rs/README.md).

Then open **System Settings → Keyboard → Text Input → Edit…**, click **+**, choose
**Khmer → Sarsay**, and add it.

| Key | Action |
|---|---|
| letters | type romanized Khmer |
| `Space` / `Enter` | commit the highlighted candidate |
| `1`–`9` | pick a candidate (a word commits that part and keeps the rest) |
| `↑` / `↓` | move the highlight |
| `Esc` | cancel |
| `Caps Lock` | switch between English and Sarsay |

More: [macos/README.md](macos/README.md).

## Web playground

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn web.app:app --port 8765     # needs the built data, see docs/engine.md
```

Then open http://localhost:8765.

## Results

[samdei-type-bench](https://huggingface.co/datasets/samdei/samdei-type-bench), 2,094 items,
character error rate (lower is better). Input typed without spaces.

| Engine | CER | Exact | Model size | ms / key (p95) |
|---|---|---|---|---|
| Native (Mac keyboard) | 0.073 | 25.1% | 21.5 MB | 0.3 (Apple M1) |
| Python | 0.076 | 24.7% | 391 MB LM | 2.6 (1 server core) |
| Python + neural reranker | 0.074 | 25.8% | + 25M-param model | 12.7 (RTX 4090) |

For reference, the bench card lists Samdei Type Mini v4.0 at 0.045 and AkaraAlpha at 0.280.
Seq2seq models are more accurate on short phrases. Sarsay is built for interactive typing:
ranked candidates on every key, piece-by-piece commit, and no length limit.
Details: [engine](docs/engine.md), [native model sizes](engine-rs/README.md), [reranker](docs/reranker.md).

## How it works

```
keys ─► lexicon trie ─► word lattice ─► beam search + syllable 4-gram LM ─► candidates
```

Every keystroke extends a lattice of possible Khmer words, built from a lexicon learned by
aligning 1.78M romanized sentence pairs. A Kneser-Ney 4-gram LM over Khmer syllables, trained on
190M syllables, ranks the paths. Chinese pinyin keyboards use the same design.

## Repository

| Path | What |
|---|---|
| `macos/` | Mac keyboard (Swift, InputMethodKit) |
| `engine-rs/` | native engine (Rust, C API) used by the Mac keyboard |
| `engine/` | reference engine (Python) |
| `pipeline/` | builds the lexicon, LM and native model; tuning and evaluation |
| `web/` | web playground (FastAPI + one HTML page) |
| `docs/` | [engine and data build](docs/engine.md), [neural reranker](docs/reranker.md), [original design](docs/design.md) |
| `results/` | benchmark reports |

## License

[MIT](LICENSE)
