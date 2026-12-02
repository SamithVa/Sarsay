"""Coordinate-descent tuning of decoder weights on the samdei dev split (never the bench).

  python -m pipeline.tune --n 400

Objective: mean CER of spaced and spaceless input.  Writes data/processed/decoder_params.json,
which engine.decoder.Decoder picks up as its defaults.
"""
import argparse
import json
from multiprocessing import Pool

from pipeline import evaluate as E
from engine.decoder import Decoder

GRID = {
    "lam_s": [0.0, 0.5, 1.0, 1.5, 2.5, 3.5],
    "lam_v": [0.5, 0.75, 1.0, 1.3, 1.7],
    "pass_cost": [1.0, 3.0, 5.0, 8.0],
    "loose_penalty": [1.5, 2.5, 4.0, 6.0],
    "pass_char": [0.0, 2.0, 4.0],
    "cap_bonus": [0.0, 3.0, 6.0],
}
TRIE_PARAMS = {"loose_penalty", "loose_level", "loose_per_key"}       # baked into the trie: needs a rebuild
DEC = None


def score(params, items, procs):
    global DEC
    E.DEC = Decoder(**params) if DEC is None or any(DEC.p.get(k) != params[k] for k in TRIE_PARAMS) \
        else DEC.__class__(lm=DEC.lm, trie=DEC.trie, **params)
    DEC = E.DEC
    out = []
    for mode in ("spaced", "nospace"):
        with Pool(procs) as pool:
            rows = pool.map(E.run_item, [(it, mode, False) for it in items], chunksize=4)
        out.append(E.summarize(rows)["cer"])
    return sum(out) / 2, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()
    items = E.load("dev", args.n)
    from engine.decoder import DEFAULTS
    params = dict(DEFAULTS)
    best, parts = score(params, items, args.procs)
    print("start", best, parts, flush=True)
    for r in range(args.rounds):
        for k, vals in GRID.items():
            for v in vals:
                if v == params[k]:
                    continue
                trial = dict(params, **{k: v})
                s, parts = score(trial, items, args.procs)
                print(f"  {k}={v}: {s:.4f} {parts}", flush=True)
                if s < best - 1e-4:
                    best, params = s, trial
            print(f"round {r} {k} -> {params[k]}  best {best:.4f}", flush=True)
    json.dump(params, open("data/processed/decoder_params.json", "w"), indent=1)
    print("final", best, params)


if __name__ == "__main__":
    main()
