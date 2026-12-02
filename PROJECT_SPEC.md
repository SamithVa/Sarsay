# Khmer Pinyin-Style IME — Project Specification & Architecture

## 1. Project Overview

**Goal:** Build a fast, spaceless, Pinyin-style Input Method Editor (IME) for Khmer where users type continuously in Latin characters (e.g., `knhomjongtovphsar`) and select Khmer words or full sentences from a live ranked candidate bar (`ខ្ញុំចង់ទៅផ្សារ`).

### Target User Experience (Pinyin-Style)
- **Spaceless continuous typing:** Users do not need to insert spaces between words (matching both Chinese Pinyin ergonomics and native Khmer script, which has no inter-word spaces).
- **Real-time candidate bar:** Updates on every keystroke (`< 10 ms` latency), showing:
  - **Candidate #1:** Best full-sentence / full-buffer conversion.
  - **Candidates #2–#3:** Alternative full-sentence conversions (beam search).
  - **Remaining candidates:** Shorter prefix/word-level candidates so the user can commit piece-by-piece when a sentence guess is wrong.
- **Familiar controls:**
  - `Space` or `Enter` commits Candidate #1.
  - `1`–`9` commits the corresponding candidate (if partial, advances the buffer to the remaining uncommitted Latin characters).
  - `Esc` cancels composition; `Shift` or raw passthrough commits literal Latin/English text.
- **Spelling flexibility:** Accepts common informal Romanized Khmer variants (`knhom`, `khnhom`, `kyom`, `nhom` → `ខ្ញុំ`).
- **Code-switching friendly:** Handles mixed Khmer + English smoothly (e.g., `otmeanwifite` → `អត់មានwifiទេ`).

---

## 2. Why a Lattice + LM Architecture (Lessons from Samdei Type)

Recent open-source neural models like **Samdei Type** (`samdei-type-mini` 7.1M, `samdei-type-base` 18.2M) show strong accuracy on short Romanized Khmer phrases (~0.052–0.058 CER on `samdei-type-bench`), but pure end-to-end Seq2Seq models have four key bottlenecks for an interactive IME:

| Bottleneck | Pure Seq2Seq (e.g., Samdei Type) | Pinyin-Style Lattice + LM (This Project) |
| :--- | :--- | :--- |
| **Long inputs** | Degrades sharply past ~132 chars (CER jumps to ~0.40, dropping/repeating words) | Scales linearly to any length; never drops or repeats words |
| **Keystroke latency** | Neural autoregressive decoding on every keystroke is heavy on CPU/battery | Trie + Viterbi/Beam search runs in `< 5–10 ms` per keystroke |
| **Candidate selection** | Designed to output one best string | Naturally generates ranked top-K full-sentence & word-level candidates |
| **Organic chat / slang** | Trained heavily on synthetic/scenario data; hard to patch quickly | Easy to extend instantly via dictionary entries & user personalization |

> **Hybrid Option (Phase 4):** A lightweight neural model like `samdei-type-mini` can still be integrated later as an *optional fallback* on short, unmatched segments—giving the best of both worlds.

---

## 3. Datasets & Open-Source Resources

No single dataset covers everything; combining four complementary sources gives full vocabulary coverage, real spelling variants, and accurate candidate ranking.

### A. Romanized Khmer ↔ Khmer Pairs (Lexicon & Variant Mining)
| Resource | Platform | Role in Project |
| :--- | :--- | :--- |
| [`samdei/samdei-type-finetuning-data`](https://huggingface.co/datasets/samdei/samdei-type-finetuning-data) | Hugging Face | Extract word/phrase-level Romanized Khmer spelling variants |
| [`samdei/samdei-type-bench`](https://huggingface.co/datasets/samdei/samdei-type-bench) | Hugging Face | Held-out evaluation benchmark (2,155 chat-style items) |
| [`pheasaKhmer/khmer-engine`](https://github.com/pheasaKhmer/khmer-engine) | GitHub | Chat-style Romanized ↔ Khmer mappings, pronunciation lexicons, and word frequencies |
| [`Chhunneng/khmer-text-transliteration`](https://github.com/Chhunneng/khmer-text-transliteration) | GitHub | Raw Latin–Khmer word pairs (`eng_khm_data.txt`, `khmer_words.txt`) |
| [`netra-ai-lab/AkaraAlpha`](https://github.com/netra-ai-lab/AkaraAlpha) | GitHub | Additional ~28.5k+ Romanized–Khmer word pairs |

### B. Dictionaries & Phonetic / G2P Data (Core Vocabulary Coverage)
| Resource | Platform | Role in Project |
| :--- | :--- | :--- |
| [`seanghay/khmer-dictionary-44k`](https://huggingface.co/datasets/seanghay/khmer-dictionary-44k) | Hugging Face | 44,700+ official Khmer words with pronunciation fields to seed base lexicon |
| [`phonsobon/khmer-pronunciation-dictionary`](https://huggingface.co/datasets/phonsobon/khmer-pronunciation-dictionary) | Hugging Face | ~39k words with phonetic syllable breakdowns (Royal Academy of Cambodia) |
| **MekongPhon** | ACL Anthology | ~1.3M orthographic–IPA pairs (useful if generating programmatic romanizations) |

### C. Khmer Text Corpora (Language Model & Candidate Ranking)
| Resource | Platform | Role in Project |
| :--- | :--- | :--- |
| [`Panhapich/khmer-text-corpus`](https://huggingface.co/datasets/Panhapich/khmer-text-corpus) | Hugging Face | ~4.8M deduplicated Khmer sentences for training unigram/bigram/trigram LMs |
| [`seanghay/awesome-khmer-language`](https://github.com/seanghay/awesome-khmer-language) | GitHub | Directory of Khmer word segmenters, Unicode normalizers, and NLP tools |

---

## 4. System Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline Data Pipeline"]
        D1["Dictionaries & G2P<br/>(khmer-dictionary-44k, pronunciation)"] --> LEX["Lexicon & Variant Builder"]
        D2["Romanized Pairs<br/>(samdei, khmer-engine, Chhunneng)"] --> LEX
        LEX --> TRIE["Multi-Variant Trie +<br/>Loose Phonetic Index"]
        D3["Khmer Text Corpus<br/>(Panhapich 4.8M sentences)"] --> SEG["Khmer Word Segmentation<br/>& Unicode Normalization"]
        SEG --> LM["N-gram Language Model<br/>(Unigram / Bigram / Trigram)"]
    end

    subgraph Online["Online Real-Time IME Engine (< 10ms)"]
        IN["User Keystrokes<br/>(e.g. 'knhomjongtov')"] --> LAT["Word Lattice (DAG) Builder<br/>(Exact + Loose + End-Prefix + Passthrough)"]
        TRIE --> LAT
        LAT --> BEAM["Viterbi / Beam Search Decoder"]
        LM --> BEAM
        USER["User Personalization DB<br/>(Recency & Custom Words)"] --> BEAM
        BEAM --> RANK["Candidate Ranker<br/>(Full Sentences + Prefix Words)"]
        RANK --> UI["IME Candidate Bar UI"]
    end
```

---

## 5. Core Algorithms & Data Structures

### 5.1 Multi-Variant Lexicon & Trie
Each entry maps a lowercase Latin key to one or more `(khmer_word, variant_cost)` pairs:

```json
{
  "knhom":  [["ខ្ញុំ", 0.0]],
  "khnhom": [["ខ្ញុំ", 0.1]],
  "kyom":   [["ខ្ញុំ", 0.2]],
  "nhom":   [["ខ្ញុំ", 0.15]],
  "tov":    [["ទៅ", 0.0], ["តូវ", 1.5]],
  "tv":     [["ទៅ", 0.3]]
}
```
- **`variant_cost`**: Small penalty (`>= 0`) so canonical/common spellings beat rare abbreviations when probabilities are tied.
- Stored in a **Trie** (or Double-Array Trie / DAWG for memory efficiency) to support fast substring scanning and prefix matching.

### 5.2 Loose Phonetic Normalizer (Fallback Index)
Because users invent spellings on the fly, maintain a secondary index keyed by a **phonetically normalized** Latin string:
- Collapse repeated letters (`soursdeyy` → `soursdey`).
- Map frequently confused digraphs/vowels to canonical tokens (e.g., `kh`/`k`, `ph`/`p`, `th`/`t`, `ch`/`j`, `ou`/`u`/`oo`, `ea`/`e`, `ei`/`ey`/`i`).
- Any match found only via the loose index incurs a configurable `loose_penalty` so exact matches always win when available.

### 5.3 Word Lattice (DAG) Construction for Spaceless Input
Given input string `S` of length `N`:
1. Create `N + 1` nodes (`0` to `N`).
2. For each start index `i` in `0 .. N-1`:
   - Walk the exact Trie from `S[i:]`. Whenever a terminal node is reached at index `j`, add directed edges `i → j` for each candidate Khmer word.
   - If no exact edges start at `i` (or scores are weak), query the loose phonetic index for spans `i → j`.
   - **End-of-buffer prefix matching:** When walking from `i` reaches `N` (end of string) at a non-terminal Trie node, pull the top-M highest-frequency completions under that Trie subtree and add prefix edges `i → N` (so typing `knhomjo` immediately predicts `ខ្ញុំចង់`).
   - **Graceful passthrough edge:** Add a heavily penalized fallback edge `i → j` for raw Latin tokens (e.g., `wifi`, `ok`, `app`, or unmatched single characters) so the lattice never dead-ends.

### 5.4 Beam Search / Viterbi Path Scoring
Score a path of Khmer words $W = (w_1, w_2, \dots, w_m)$ covering `S[0:N]`:

$$\text{Score}(W) = \sum_{k=1}^{m} \Big( \log P_{\text{LM}}(w_k \mid w_{k-2}, w_{k-1}) - \lambda_v \cdot \text{variant\_cost}(w_k) - \lambda_s + \lambda_u \cdot \text{user\_boost}(w_k) \Big)$$

Where:
- $\log P_{\text{LM}}$: Smoothed bigram/trigram log-probability (e.g., Kneser-Ney smoothing via KenLM or compact Katz backoff table).
- $\lambda_v$: Weight on spelling-variant / loose-match penalty.
- $\lambda_s$: Per-segment penalty (prevents over-segmenting `soksabay` into `sok + sa + bay` when `សុខសប្បាយ` exists as one word).
- $\lambda_u$: Boost for words/bigrams the user recently committed.

Maintain top `B` beams (e.g., `B = 8–16`) at each node `j`.

### 5.5 Candidate Bar Construction
To match Pinyin usability, combine **full-buffer** and **prefix** candidates in the UI list:
1. **Slots 1–3:** Top unique full-buffer paths (`0 → N`) from beam search.
2. **Slots 4+:** Top single-word / multi-word prefix candidates starting at index `0` (sorted by span length and unigram/bigram score).
   - If the user selects a prefix candidate covering `0 → k`, commit that Khmer word, keep `S[k:N]` in the active buffer, and re-decode immediately.

---

## 6. Handling Khmer-Specific Challenges

1. **Khmer Unicode Normalization:**
   - Khmer allows multiple valid Unicode sequences that look identical (e.g., ordering of Coeng `្`, consonant shifters, and vowels).
   - Normalize all dictionary entries and corpus text using a standard Khmer normalizer (e.g., `khmernormalizer` / ICU rules) before building the Trie and LM so identical words don't split probability mass.
2. **Word Segmentation for LM Training:**
   - Because Khmer text has no spaces between words, segment `Panhapich/khmer-text-corpus` using an existing Khmer word segmenter (e.g., `khmer-nltk` or CRF/BiLSTM segmenter from `awesome-khmer-language`) before counting n-grams.
3. **English–Khmer Code-Switching:**
   - Include a compact top-5,000 common English words list (e.g., `wifi`, `ok`, `meeting`, `email`, `coffee`, `fb`) as low-penalty passthrough entries so sentences like `otmeanwifite` decode cleanly as `អត់មានwifiទេ`.
4. **Punctuation & Numbers:**
   - Map standard punctuation cleanly (e.g., `.` → `។`, `?` → `?`) and support toggling between Arabic digits (`0-9`) and Khmer digits (`០-៩`).

---

## 7. Evaluation Plan & Target Metrics

Evaluate on `samdei/samdei-type-bench` (both with spaces stripped and with original spacing) plus a custom long-input stress test (`> 150` characters):

- **Top-1 Sentence Accuracy & CER:** Character Error Rate of Candidate #1 (target: competitive with `samdei-type-base` on short inputs, dramatically better on `> 132` chars).
- **Top-5 Recall:** How often the intended word/sentence appears in the top 5 candidates.
- **Keystroke Savings Rate (KSR):** Average keystrokes needed with prefix completion vs. typing full Latin strings.
- **Latency:** `p95 < 10 ms` per keystroke on CPU (desktop/web) and `< 15 ms` on mobile.
- **Memory Footprint:** Target `< 30 MB` compressed lexicon + quantized bigram LM for easy web/mobile bundling.

---

## 8. Phased Implementation Roadmap

### Phase 1: Offline Data Pipeline & CLI Engine
- Download and normalize `seanghay/khmer-dictionary-44k`, `pheasaKhmer/khmer-engine`, and `samdei/samdei-type-finetuning-data`.
- Build the multi-variant lexicon (`lexicon.json` / binary Trie) and train a bigram/trigram LM on a sample of `Panhapich/khmer-text-corpus`.
- Implement the spaceless lattice + beam search decoder in Python (or Rust/TypeScript) and benchmark on `samdei-type-bench`.

### Phase 2: Interactive Web Playground (MVP)
- Build a lightweight web app (HTML/TS + FastAPI or pure in-browser WASM/JS) with a real Pinyin-style floating candidate bar.
- Test real-world typing feel, tune segment/variant penalties, and collect edge cases.

### Phase 3: Fuzzy Matching, Code-Switching & Personalization
- Add the loose phonetic normalizer for unseen spellings.
- Add English passthrough dictionary for seamless code-switching.
- Add a local user-history store (SQLite / IndexedDB) that learns the user's personal spelling habits and frequent phrases.

### Phase 4: Native OS / Mobile IME & Optional Neural Hybrid
- Wrap the core engine (ideally compiled to Rust/C++/WASM) into target platform IMEs:
  - **macOS:** InputMethodKit
  - **Windows:** Text Services Framework (TSF)
  - **Linux:** Fcitx5 / IBus
  - **Mobile:** iOS Keyboard Extension / Android InputMethodService
- *(Optional)* Add `samdei-type-mini` (ONNX/int8) as an async fallback candidate when the lattice hits a low-confidence span.

---

## 9. Suggested Repository Structure

```text
khmer-pinyin-ime/
├── PROJECT_SPEC.md          # This design document
├── data/
│   ├── raw/                 # Downloaded HF/GitHub datasets (gitignored)
│   └── processed/           # Normalized lexicon, Trie, and n-gram LM binaries
├── pipeline/
│   ├── build_lexicon.py     # Merge dictionaries + Romanized variants
│   ├── train_lm.py          # Segment Khmer corpus & build n-gram LM
│   └── evaluate.py          # Run CER / Top-K benchmarks on samdei-type-bench
├── engine/
│   ├── normalizer.py        # Khmer Unicode & loose phonetic normalization
│   ├── trie.py              # Multi-variant Trie with prefix lookup
│   ├── lattice.py           # Spaceless DAG builder
│   └── decoder.py           # Beam search / Viterbi + candidate ranker
└── web/                     # Interactive Pinyin-style typing playground
```
