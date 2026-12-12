"""
BP-guided decimation (BPGD) for planted 3-coloring, the standard alternative to reinforcement
(Montanari, Ricci-Tersenghi and Semerjian 2007; Ricci-Tersenghi and Semerjian 2009), on the
same seeded graphs as the system (same --base-seed).

One attempt: vanilla damped BP (same update, damping and initialization as the main pipeline)
for `--t0` iterations; then rounds of: fix the `--frac` * N free vertices with the most
polarized beliefs to their argmax color (a fixed vertex sends a hard message), run `--t-inner`
more iterations.  When every vertex is fixed, the coloring goes through the same greedy repair
sweep (up to 50 passes) and succeeds if it is proper.  Attempts are batched on the GPU.

  python experiments/baselines/bp_decimation.py --n 1000 --c 4.5 4.64 --n-inst 30 --attempts 10 --t0 3000 \
      --base-seed 10 --out results/heldout/bpgd10_n1000.jsonl
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--c", type=float, nargs="+", required=True)
    p.add_argument("--n-inst", type=int, default=20)
    p.add_argument("--attempts", type=int, default=20, help="independent attempts per graph (one GPU batch)")
    p.add_argument("--t0", type=int, default=1000, help="BP iterations before the first fixing")
    p.add_argument("--t-inner", type=int, default=20, help="BP iterations between fixing rounds")
    p.add_argument("--frac", type=float, default=0.02, help="fraction of N fixed per round")
    p.add_argument("--base-seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    return p.parse_args()


def bpgd_batch(inst, B, t0, t_inner, frac, seed, dev):
    """Returns (B, n) colorings from B independent BPGD runs."""
    import torch
    n = inst["n"]
    src, dst, rev = inst["src_t"], inst["dst_t"], inst["rev_t"]
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    m2 = len(src)
    psi = torch.rand((B, m2, 3), generator=g, device=dev) * 0.2 + 0.9
    psi = psi / 3.0 + torch.randn((B, m2, 3), generator=g, device=dev) * 0.02
    psi = psi.clamp(min=1e-6)
    psi = psi / psi.sum(-1, keepdim=True)
    field = torch.zeros((B, n, 3), device=dev)          # 0 for free vertices; hard field for fixed ones
    fixed = torch.zeros((B, n), dtype=torch.bool, device=dev)
    color = torch.zeros((B, n), dtype=torch.long, device=dev)
    per_round = max(1, int(round(frac * n)))

    def iterate(psi, steps):
        S = None
        for _ in range(steps):
            logterm = torch.log(torch.clamp(1.0 - psi, min=1e-12))
            S = torch.zeros((B, n, 3), device=dev).index_add_(1, dst, logterm) + field
            new = torch.softmax(S[:, src, :] - logterm[:, rev, :], dim=-1)
            psi = 0.5 * psi + 0.5 * new
        logterm = torch.log(torch.clamp(1.0 - psi, min=1e-12))
        S = torch.zeros((B, n, 3), device=dev).index_add_(1, dst, logterm) + field
        return psi, torch.softmax(S, dim=-1)

    psi, belief = iterate(psi, t0)
    while not bool(fixed.all()):
        bias = belief.max(dim=-1).values.masked_fill(fixed, -1.0)
        k = min(per_round, int((~fixed).sum(dim=1).min()))
        k = max(k, 1)
        idx = bias.topk(k, dim=1).indices                              # (B, k) most polarized free vertices
        valid = ~fixed.gather(1, idx)
        col = belief.argmax(-1).gather(1, idx)
        fixed.scatter_(1, idx, valid | fixed.gather(1, idx))
        color.scatter_(1, idx, torch.where(valid, col, color.gather(1, idx)))
        hard = torch.full((B, n, 3), -1e4, device=dev)
        hard.scatter_(2, color.unsqueeze(-1), 0.0)
        field = torch.where(fixed.unsqueeze(-1), hard, torch.zeros_like(hard))
        if bool(fixed.all()):
            break
        psi, belief = iterate(psi, t_inner)
    return color


def main():
    a = parse_args()
    import torch
    from fixed_budget_bp.graphs import build_instance
    from fixed_budget_bp.repair import check_candidates

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    opts = {"device": dev, "base_seed": a.base_seed}
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(json.loads(l)["c"], json.loads(l)["i"]) for l in f}
    with mp.get_context("spawn").Pool(a.workers) as pool, open(a.out, "a") as out:
        for c in a.c:
            t0 = time.time()
            for i in range(a.n_inst):
                if (c, i) in done:
                    continue
                inst = build_instance(a.n, c, i, opts)
                t1 = time.time()
                cols = bpgd_batch(inst, a.attempts, a.t0, a.t_inner, a.frac, inst["seed"] % (2 ** 31 - 1), dev)
                cols = cols.cpu().numpy()
                raw = (cols[:, inst["eu"]] != cols[:, inst["ev"]]).all(axis=1)
                parts = [p for p in np.array_split(np.arange(len(cols)), a.workers) if len(p)]
                jobs = [(inst["indptr"], inst["indices"], inst["eu"], inst["ev"], cols[p], 50, False) for p in parts]
                rep = np.concatenate([fn for _, fn, _ in pool.map(check_candidates, jobs)]) | raw
                out.write(json.dumps({"n": a.n, "c": c, "i": i, "seed": inst["seed"], "attempts": a.attempts,
                                      "succ_raw": int(raw.sum()), "succ_rep50": int(rep.sum()),
                                      "t0": a.t0, "t_inner": a.t_inner, "frac": a.frac,
                                      "seconds": round(time.time() - t1, 2)}) + "\n")
                out.flush()
            print(f"n={a.n} c={c} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
