"""Train the character-level reranker LM (engine/nlm.py) on data/processed/nlm/*.bin.

  CUDA_VISIBLE_DEVICES=4 python -m pipeline.train_nlm --name base --d 512 --layers 8 --heads 8
  CUDA_VISIBLE_DEVICES=5 python -m pipeline.train_nlm --name small --d 256 --layers 6 --heads 4

Fine-tune on in-domain text mixed with the corpus (part of each batch from indomain.bin):

  CUDA_VISIBLE_DEVICES=5 python -m pipeline.train_nlm --name small_ft --init small --mix 0.5 \
      --steps 4000 --lr 3e-4 --warmup 100 --d 256 --layers 6 --heads 4 --batch 128

Random 384-char windows of the line stream, AdamW, cosine LR, bf16.  Writes
data/processed/nlm/<name>.pt (best val loss) and logs val bits per char.
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from engine.nlm import GPT

D = "data/processed/nlm"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--block", type=int, default=384)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--init", default="", help="start from data/processed/nlm/<init>.pt")
    ap.add_argument("--mix", type=float, default=0.0, help="fraction of each batch from indomain.bin")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    itos = json.load(open(f"{D}/vocab.json"))["itos"]
    train = np.memmap(f"{D}/train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(f"{D}/val.bin", dtype=np.uint16, mode="r")
    log(f"train {len(train)} val {len(val)} tokens, vocab {len(itos)}")
    dev = "cuda"
    model = GPT(len(itos), args.d, args.layers, args.heads, args.block).to(dev)
    if args.init:
        model.load_state_dict(torch.load(f"{D}/{args.init}.pt", map_location="cpu", weights_only=True)["model"])
        log(f"initialized from {args.init}")
    indom = np.memmap(f"{D}/indomain.bin", dtype=np.uint16, mode="r") if args.mix else None
    log(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)
    cmodel = torch.compile(model)
    rng = np.random.default_rng(0)
    B, T = args.batch, args.block

    def batch(data, gen=rng, mix=0.0):
        nb = int(round(B * mix))
        src = [(indom, i) for i in gen.integers(0, len(indom) - T - 1, nb)] if nb else []
        src += [(data, i) for i in gen.integers(0, len(data) - T - 1, B - nb)]
        x = np.stack([d[i:i + T] for d, i in src]).astype(np.int64)
        y = np.stack([d[i + 1:i + T + 1] for d, i in src]).astype(np.int64)
        return (torch.from_numpy(x).pin_memory().to(dev, non_blocking=True),
                torch.from_numpy(y).pin_memory().to(dev, non_blocking=True))

    @torch.no_grad()
    def evaluate(n=100):
        model.eval()
        g = np.random.default_rng(123)
        tot = 0.0
        for _ in range(n):
            x, y = batch(val, g)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = cmodel(x)
            tot += torch.nn.functional.cross_entropy(lo.float().view(-1, lo.size(-1)), y.view(-1)).item()
        model.train()
        return tot / n

    best = 1e9
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(step / args.warmup, 0.5 * (1 + math.cos(math.pi * step / args.steps)) * 0.9 + 0.1)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch(train, mix=args.mix)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = cmodel(x)
        loss = torch.nn.functional.cross_entropy(lo.float().view(-1, lo.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            tps = step * B * T / (time.time() - t0)
            log(f"step {step} loss {loss.item():.4f} lr {lr:.2e} {tps / 1e3:.0f}k tok/s")
        if step % args.eval_every == 0 or step == args.steps:
            v = evaluate()
            log(f"step {step} val {v:.4f} nats/char = {v / math.log(2):.4f} bpc")
            if v < best:
                best = v
                torch.save({"cfg": model.cfg, "model": model.state_dict(), "itos": itos,
                            "step": step, "val_nats": v}, f"{D}/{args.name}.pt")
    log(f"done, best val {best:.4f} nats/char, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
