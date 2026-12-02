"""Character-level causal transformer LM, used to rerank the decoder's top-K sentences.

The model reads text in the form lm_text() gives (normalized Khmer, spaces only
between Latin/digit characters).  Newline is both line separator and BOS/EOS, so
previously committed text can be given as context: "\n" + context + "\n" + cand.

  lm = CharLM.load("data/processed/nlm/base.pt", device="cuda")
  lm.score(["ខ្ញុំទៅផ្សារ", "ខ្ញុំទៅផ្សា"], context="")   # -> log P of each, incl. EOS
"""
import json
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.normalizer import normalize_khmer

_WS = re.compile(r"\s+")
_DROP_SPACE = re.compile(r"(?<![A-Za-z0-9]) | (?![A-Za-z0-9])")


def lm_text(s):
    s = _WS.sub(" ", normalize_khmer(s)).strip()
    return _DROP_SPACE.sub("", s)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        if mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, vocab, d=512, layers=8, heads=8, block=384):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, block=block)
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("out.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, mask=None):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))


class CharLM:
    def __init__(self, model, itos, device):
        self.model = model.eval()
        self.itos = itos
        self.stoi = {c: i for i, c in enumerate(itos)}
        self.device = device
        self.block = model.cfg["block"]
        self.dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    @classmethod
    def load(cls, path, device="cuda", threads=None):
        if threads:
            torch.set_num_threads(threads)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m = GPT(**ck["cfg"])
        m.load_state_dict(ck["model"])
        m.to(device)
        return cls(m, ck["itos"], device)

    def encode(self, s):
        return [self.stoi.get(c, 1) for c in s]

    @torch.no_grad()
    def score(self, cands, context=""):
        """Total log P(cand + EOS | context) for each candidate string (natural log)."""
        if not cands:
            return []
        ctx = self.encode(lm_text(context))
        bodies = [self.encode(lm_text(c)) + [0] for c in cands]
        Lmax = max(len(b) for b in bodies)
        room = self.block - 1 - Lmax - (1 if ctx else 0)
        ctx = ([0] + ctx[-room:]) if ctx and room > 0 else []
        pre = [0] + ctx                          # BOS (+ context + separator)
        T = len(pre) + Lmax - 1
        if T > self.block:                       # candidate itself too long: keep its tail
            cut = T - self.block
            bodies = [b[cut:] if len(b) > cut else b for b in bodies]
            T = self.block
        x = torch.zeros(len(cands), T, dtype=torch.long)
        y = torch.full((len(cands), T), -1, dtype=torch.long)
        for r, b in enumerate(bodies):
            seq = pre + b
            n = min(len(seq) - 1, T)
            x[r, :n] = torch.tensor(seq[:n])
            y[r, len(pre) - 1:n] = torch.tensor(seq[len(pre):n + 1])
        x, y = x.to(self.device), y.to(self.device)
        with torch.autocast(device_type="cuda" if self.device.startswith("cuda") else "cpu",
                            dtype=self.dtype, enabled=self.device.startswith("cuda")):
            logits = self.model(x)
        lp = F.log_softmax(logits.float(), dim=-1)
        tok = lp.gather(2, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        tok = tok.masked_fill(y < 0, 0.0)
        return tok.sum(1).tolist()
