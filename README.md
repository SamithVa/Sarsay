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
| Python | 0.068 | 467 MB | 3.4 |
| Python + neural reranker | 0.065 | + 25M params | 15.4 (GPU) |

The Rust row is for the model exported before the Phase 4 lexicon and LM; it needs a re-export
to pick them up. ms / key is p95.

## Learn more

- [How it works and how to rebuild the data](docs/engine.md) · [Error analysis and candidate generation](docs/candidates.md)
- [Mac keyboard](macos/README.md) · [Rust engine and model sizes](engine-rs/README.md) · [Neural reranker](docs/reranker.md)
- [Web playground](docs/engine.md#command-line-and-web-playground) · [Original design](docs/design.md)

## License

[MIT](LICENSE)
