# Neural reranker (optional)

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
CUDA_VISIBLE_DEVICES=0 KH_RERANK=base_ft KH_RERANK_DEVICE=cuda .venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8765
```
