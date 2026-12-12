"""
Run the system, TabuCol or HEA on an `other_graphs` family (non-planted / flat instances).
One JSON line per graph; resumable.

  system   the paper's system (K = 10, T = 1000, P = 5, damping 0.5, the four rates), GPU;
           records per-restart repair sweeps (passes) like record_restarts.py
  tabucol  one run, --time-limit seconds on one core
  hea      one run, --time-limit seconds on one core

  python experiments/run_other.py --family flat --n 1000 --param 4.4 4.6 --method system \
      --out results/cor/other_flat_system_n1000.jsonl
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "baselines"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=["gnp", "reg", "flat"], required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--param", type=float, nargs="+", required=True)
    p.add_argument("--n-inst", type=int, default=30)
    p.add_argument("--method", choices=["system", "tabucol", "hea"], required=True)
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--base-seed", type=int, default=10)
    p.add_argument("--out", required=True)
    return p.parse_args()


def _ls_job(args):
    from other_graphs import make_other
    from fixed_budget_bp.repair import to_csr
    from run_tabucol import work
    family, n, param, i, base_seed, solver, tl = args
    e, _, s = make_other(family, n, param, i, base_seed)
    A = np.zeros((n, n), np.int8)
    A[e[:, 0], e[:, 1]] = 1
    A[e[:, 1], e[:, 0]] = 1
    indptr, indices = to_csr(A)
    r = work((indptr, indices, s + 17, 10 ** 10, tl, solver))
    r.update({"n": n, "c": param, "i": i, "seed": s, "m": len(e), "time_limit": tl, "solver": solver})
    return r


def main():
    a = parse_args()
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(json.loads(l)["c"], json.loads(l)["i"]) for l in f}
    todo = [(c, i) for c in a.param for i in range(a.n_inst) if (c, i) not in done]
    out = open(a.out, "a")
    if a.method in ("tabucol", "hea"):
        from run_tabucol import _init_worker
        jobs = [(a.family, a.n, c, i, a.base_seed, a.method, a.time_limit) for c, i in todo]
        with mp.get_context("spawn").Pool(a.workers, initializer=_init_worker) as pool:
            for r in pool.imap_unordered(_ls_job, jobs):
                out.write(json.dumps(r) + "\n")
                out.flush()
        print(f"{a.family} n={a.n} {a.method} done", flush=True)
        return
    import torch
    from fixed_budget_bp.bp import _bp_batch_step
    from fixed_budget_bp.repair import passes_batch
    from fixed_budget_bp.system import DAMPING, SYSTEM, TOL, batch_seed
    from other_graphs import build_other
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    K, rates = SYSTEM["K"], SYSTEM["rates"]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for c, i in todo:
            g0 = time.time()
            inst = build_other(a.family, a.n, c, i, {"device": dev, "base_seed": a.base_seed})
            rho = torch.as_tensor([rates[k % len(rates)] for k in range(K)], device=dev)
            if dev == "cuda":
                torch.cuda.synchronize()
            s0 = time.time()
            _, it, cv, ck = _bp_batch_step(inst["A"], inst["src_t"], inst["dst_t"], inst["rev_t"], rho, DAMPING,
                                           SYSTEM["T"], seed=batch_seed(inst["seed"], 0), batch_size=K, q=3,
                                           device=dev, tol=TOL, return_info=True, checkpoints=[SYSTEM["T"]])
            cols = ck[SYSTEM["T"]].cpu().numpy()
            bp_s = time.time() - s0
            parts = [p for p in np.array_split(np.arange(K), min(K, a.workers)) if len(p)]
            jobs = [(inst["indptr"], inst["indices"], inst["eu"], inst["ev"], cols[p], SYSTEM["P"]) for p in parts]
            passes = np.concatenate(pool.map(passes_batch, jobs)).astype(int).tolist()
            ok = any(0 <= k <= SYSTEM["P"] for k in passes)
            rec = {"n": a.n, "c": c, "i": i, "seed": inst["seed"], "m": inst["m"], "family": a.family,
                   "passes": passes, "success": ok, "iters": it.cpu().numpy().tolist(),
                   "bp_seconds": round(bp_s, 3), "seconds": round(time.time() - g0, 3)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
    print(f"{a.family} n={a.n} system done", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
