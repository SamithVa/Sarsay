# Sarsay សរសេរ

A pinyin-style Khmer keyboard. Type romanized Khmer without spaces and pick the Khmer sentence.

<p align="center">
  <img src="assets/demo.gif" alt="Typing romanized Khmer in Sarsay and picking candidates" width="720">
</p>

```
knhomjongtovphsar  →  ខ្ញុំចង់ទៅផ្សារ
otmeanwifite       →  អត់មានwifiទេ
```

No spaces needed, loose spelling is fine (`knhom`, `kyom` → ខ្ញុំ), and English words pass through.
The Mac keyboard runs offline with a 21.5 MB model at about 0.3 ms per key.

## Install (macOS)

Needs the Xcode Command Line Tools and Rust.

```bash
git clone https://github.com/SamithVa/Sarsay.git && cd Sarsay
curl -L --create-dirs -o engine-rs/model/sarsay.bin \
  https://github.com/SamithVa/Sarsay/releases/download/model-v1/sarsay.bin
cd macos && make install
```

Then add it in **System Settings → Keyboard → Text Input → Edit… → + → Khmer → Sarsay**.

> The `model-v1` release is not published yet. Until it is, build the model with
> [`pipeline/export_native.py`](engine-rs/README.md#model).

## Keys

| Key | Action |
|---|---|
| `Space` / `Enter` | commit the highlighted candidate |
| `1`–`9` | pick a candidate |
| `↑` / `↓` | move the highlight |
| `Esc` | cancel |
| `Caps Lock` | switch English ↔ Sarsay |

## Results

[samdei-type-bench](https://huggingface.co/datasets/samdei/samdei-type-bench), 2,094 sentences typed without spaces.

| Engine | Character error rate | Size | ms / key |
|---|---|---|---|
| Mac keyboard (Rust) | 0.073 | 21.5 MB | 0.3 |
| Python | 0.076 | 391 MB | 2.6 |
| Python + neural reranker | 0.074 | + 25M params | 12.7 (GPU) |

## How it works

```mermaid
flowchart LR
    K["knhomjongtovphsar"] --> L["Lexicon lookup<br/>knhom → ខ្ញុំ, jong → ចង់ …"]
    L --> G["Word lattice<br/>every possible split"]
    G --> B["Beam search<br/>+ syllable 4-gram LM"]
    B --> C["ខ្ញុំចង់ទៅផ្សារ"]
```

Each key extends a lattice of possible Khmer words, taken from a lexicon learned from 1.78M
romanized sentence pairs. A language model trained on 190M Khmer syllables picks the most likely
path. Read the step-by-step walkthrough with diagrams:
**[How Sarsay works](docs/how-it-works.md)** (also on [my blog](https://samithva.github.io/posts/llm/2026-12-02-sarsay-khmer-ime/)).

## Learn more

- [Engine details and how to rebuild the data](docs/engine.md)
- [Mac keyboard](macos/README.md) · [Rust engine and model sizes](engine-rs/README.md) · [Neural reranker](docs/reranker.md)
- [Web playground](docs/engine.md#command-line-and-web-playground) · [Original design](docs/design.md)

## License

[MIT](LICENSE)
