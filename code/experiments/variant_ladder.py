"""
Component study: which parts of the system are needed.  Runs one BP variant on seeded planted graphs and
records, for every restart, enough to score the variant with and without repair:

  damping   --damping (0.5 = the system; 0 = plain synchronous BP)
  reinforce --rho-values (the system's four rates; 0 = vanilla BP)
  repair    scored offline: P = 0 (decode must already be proper) or P = 5 (the system)

Everything else is the system's: K restarts per graph run as one GPU batch, iteration cap T, tol 1e-7 with
batch stopping, argmax decode at T.  The random start of each restart is the system's (same batch seed), so
arms are paired: they differ only in the component switched off, on identical graphs and initial messages.

Per graph one JSON line with, per restart:
  raw_conf   monochromatic edges of the decode
  passes     repair sweeps needed (0 = already proper, -1 = not within --max-passes)
  rep_conf   monochromatic edges after at most --max-passes sweeps
  iters      BP iterations run;  conv  max message change < tol at the stop

  python experiments/variant_ladder.py --n 1000 --c 4.5 --damping 0 --rho-values 0 --out results/ladder/d0_r0_n1000.jsonl
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--c", type=float, nargs="+", required=True)
    p.add_argument("--n-inst", type=int, default=30)
    p.add_argument("--attempts", type=int, default=10)
    p.add_argument("--rho-values", type=float, nargs="+", default=[1e-4, 3e-4, 1e-2, 3e-5])
    p.add_argument("--damping", type=float, default=0.5)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--max-passes", type=int, default=5)
    p.add_argument("--tol", type=float, default=1e-7)
    p.add_argument("--base-seed", type=int, default=10)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    return p.parse_args()


def repair_worker(args):
    """(sweeps needed, conflicts after at most max_passes sweeps) for each coloring in cands."""
    from fixed_budget_bp.repair import repair_csr, repair_passes_needed, count_conflicts_csr
    indptr, indices, eu, ev, cands, max_passes = args
    out = []
    for col in cands:
        k = repair_passes_needed(indptr, indices, eu, ev, col, max_passes)
        rep, _, _ = repair_csr(indptr, indices, eu, ev, col, max_passes)
        out.append((k, count_conflicts_csr(eu, ev, rep)))
    return out


def main():
    a = parse_args()
    import torch
    from fixed_budget_bp.bp import _bp_batch_step
    from fixed_budget_bp.graphs import build_instance
    from fixed_budget_bp.system import batch_seed

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    opts = {"device": dev, "base_seed": a.base_seed}
    K, L = a.attempts, len(a.rho_values)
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
                g0 = time.time()
                inst = build_instance(a.n, c, i, opts)
                if dev == "cuda":
                    torch.cuda.synchronize()
                s0 = time.time()
                rho = torch.as_tensor([a.rho_values[k % L] for k in range(K)], device=dev)
                _, it, cv, ck = _bp_batch_step(inst["A"], inst["src_t"], inst["dst_t"], inst["rev_t"], rho,
                                               a.damping, a.T, seed=batch_seed(inst["seed"], 0), batch_size=K,
                                               q=3, device=dev, tol=a.tol, return_info=True, checkpoints=[a.T])
                dec = ck[a.T]
                raw = (dec[:, inst["eu_t"]] == dec[:, inst["ev_t"]]).sum(dim=1).cpu().numpy()
                cols = dec.cpu().numpy()
                bp_s = time.time() - s0
                parts = [p for p in np.array_split(np.arange(K), min(K, a.workers)) if len(p)]
                jobs = [(inst["indptr"], inst["indices"], inst["eu"], inst["ev"], cols[p], a.max_passes) for p in parts]
                rr = [x for part in pool.map(repair_worker, jobs) for x in part]
                rec = {"n": a.n, "c": c, "i": i, "seed": inst["seed"], "m": inst["m"],
                       "damping": a.damping, "rho_values": list(a.rho_values), "attempts": K, "T": a.T,
                       "max_passes": a.max_passes,
                       "raw_conf": raw.tolist(), "passes": [int(k) for k, _ in rr], "rep_conf": [int(r) for _, r in rr],
                       "iters": it.cpu().numpy().tolist(), "conv": cv.cpu().numpy().astype(int).tolist(),
                       "bp_seconds": round(bp_s, 3), "build_seconds": round(s0 - g0, 3), "seconds": round(time.time() - g0, 3)}
                out.write(json.dumps(rec) + "\n")
                out.flush()
            print(f"n={a.n} c={c} damping={a.damping} rho={a.rho_values} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
