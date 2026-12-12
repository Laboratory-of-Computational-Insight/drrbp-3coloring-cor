"""
Runs the system on seeded planted graphs and records every restart (one JSON line per graph).

For each graph: `--attempts` restarts, restart k using rate rho_values[k mod L]; for each restart and
each iteration cap in `--checkpoints`, the number of repair sweeps its decode needs (0 = already proper,
-1 = not within `--max-passes`).  The defaults are the paper's system, so the held-out run is

  python experiments/record_restarts.py --n 1000 --c 4.5 4.6 --n-inst 30 --base-seed 10 --out results/heldout/held10_n1000.jsonl

and a graph counts as colored iff some restart has 0 <= sweeps <= P (fixed_budget_bp.scoring.colored).
The development recording (many rates, several caps, used only to choose the budget) is the same script
with other arguments; see experiments/scripts/development.sh.  Resumable: graphs already in --out are skipped.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--c", type=float, nargs="+", required=True)
    p.add_argument("--n-inst", type=int, default=30)
    p.add_argument("--inst", type=int, nargs="+", default=None, help="explicit graph indices (overrides --n-inst)")
    p.add_argument("--attempts", type=int, default=10, help="restarts per graph (the system: K = 10)")
    p.add_argument("--rho-values", type=float, nargs="+", default=[1e-4, 3e-4, 1e-2, 3e-5],
                   help="rates, cycled in this order (the system's four rates)")
    p.add_argument("--checkpoints", type=int, nargs="+", default=[1000], help="iteration caps (the system: T = 1000)")
    p.add_argument("--chunk", type=int, default=10, help="restarts per GPU batch (all 10 at once for the system)")
    p.add_argument("--max-passes", type=int, default=5, help="repair sweeps counted (the system: P = 5); beyond: -1")
    p.add_argument("--tol", type=float, default=1e-7)
    p.add_argument("--base-seed", type=int, default=10, help="graph set: 8, 9 development; 10 held-out")
    p.add_argument("--workers", type=int, default=6, help="CPU processes for repair")
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    a = parse_args()
    import torch
    from fixed_budget_bp.graphs import build_instance
    from fixed_budget_bp.system import run_arm_record

    opts = {"device": a.device or ("cuda" if torch.cuda.is_available() else "cpu"), "tol": a.tol,
            "base_seed": a.base_seed, "workers": a.workers, "chunk": a.chunk, "max_passes": a.max_passes}
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(json.loads(l)["c"], json.loads(l)["i"]) for l in f}
    with mp.get_context("spawn").Pool(a.workers) as pool, open(a.out, "a") as out:
        for c in a.c:
            t0 = time.time()
            for i in (a.inst if a.inst is not None else range(a.n_inst)):
                if (c, i) in done:
                    continue
                inst = build_instance(a.n, c, i, opts)
                rec = run_arm_record(inst, a.rho_values, a.attempts, a.checkpoints, opts, pool)
                rec.update({"n": a.n, "c": c, "i": i, "seed": inst["seed"], "m": inst["m"]})
                out.write(json.dumps(rec) + "\n")
                out.flush()
            print(f"n={a.n} c={c} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
