"""
Parallel TabuCol: R independent runs per graph (one per core), each capped at --time-limit seconds; the
graph is colored if any run colors it.  Run 0 is the single run already recorded by run_tabucol.py (seed
offset 17); this script adds runs 1..R-1 (seed offset 17 + 1000 j) on the graphs that run 0 did not color
within the time limit, so the cost is paid only where it matters.

  python experiments/baselines/run_tabucol_portfolio.py --n 2000 --c 4.4 4.5 --runs 16 --time-limit 10 \
      --single results/cor/tabu10_n2000.jsonl --out results/cor/tabupf10_n2000.jsonl
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_tabucol import _init_worker, work  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--c", type=float, nargs="+", required=True)
    p.add_argument("--n-inst", type=int, default=30)
    p.add_argument("--runs", type=int, default=16, help="parallel runs per graph, including the recorded run 0")
    p.add_argument("--time-limit", type=float, default=10.0)
    p.add_argument("--single", required=True, help="run_tabucol.py output for the same graphs (run 0)")
    p.add_argument("--base-seed", type=int, default=10)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    a = parse_args()
    from fixed_budget_bp.graphs import build_instance

    with open(a.single) as f:
        run0 = {(r["c"], r["i"]): r for r in map(json.loads, f)}
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(json.loads(l)["c"], json.loads(l)["i"]) for l in f}
    opts = {"device": "cpu", "base_seed": a.base_seed}
    with mp.get_context("spawn").Pool(a.workers, initializer=_init_worker) as pool, open(a.out, "a") as out:
        for c in a.c:
            t0 = time.time()
            for i in range(a.n_inst):
                if (c, i) in done:
                    continue
                r0 = run0[(c, i)]
                rec = {"n": a.n, "c": c, "i": i, "runs": a.runs, "time_limit": a.time_limit,
                       "run0_seconds": r0["seconds"] if r0["success"] else None}
                if r0["success"] and r0["seconds"] <= a.time_limit:
                    rec.update({"success": True, "first_seconds": r0["seconds"], "extra": []})
                else:
                    x = build_instance(a.n, c, i, opts)
                    jobs = [(x["indptr"], x["indices"], x["seed"] + 17 + 1000 * j, 10 ** 10, a.time_limit)
                            for j in range(1, a.runs)]
                    res = pool.map(work, jobs, chunksize=1)
                    ok = [r["seconds"] for r in res if r["success"]]
                    rec.update({"success": bool(ok), "first_seconds": min(ok) if ok else None,
                                "extra": [{k: r[k] for k in ("success", "seconds", "best_conflicts")} for r in res]})
                out.write(json.dumps(rec) + "\n")
                out.flush()
            print(f"n={a.n} c={c} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
