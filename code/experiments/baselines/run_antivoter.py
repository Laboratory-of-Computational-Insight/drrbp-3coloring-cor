"""
Run the Petford--Welsh antivoter baseline on the same seeded planted graphs as the system (same --base-seed),
so results are graph-for-graph paired with it.  --impl py: the pure-Python `antivoter.py` (step counts
only); --impl nb: the numba port `antivoter_nb.py`, which also records wall-clock seconds per run.

  python experiments/baselines/run_antivoter.py --n 1000 --c 4.5 4.64 --n-inst 30 --steps-mult 50000 \
      --base-seed 10 --out results/heldout/av10_n1000.jsonl

Light top-level imports only (spawn workers re-import this file); the torch
based instance generator is imported inside main().
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--c", type=float, nargs="+", required=True)
    p.add_argument("--n-inst", type=int, default=100)
    p.add_argument("--steps-mult", type=int, default=1000, help="step budget = mult * n")
    p.add_argument("--base-seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--impl", choices=["py", "nb"], default="py")
    p.add_argument("--out", required=True)
    return p.parse_args()


def _init_nb():
    import antivoter_nb
    antivoter_nb.warmup()


def work_nb(args):
    import antivoter_nb
    indptr, indices, max_steps, seed = args
    return antivoter_nb.antivoter(indptr, indices, max_steps, seed)


def work_py(args):
    from antivoter import work
    ok, steps = work(args)
    return {"success": bool(ok), "steps": steps}


def main():
    a = parse_args()
    from fixed_budget_bp.graphs import build_instance

    opts = {"device": "cpu", "base_seed": a.base_seed}
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(json.loads(l)["c"], json.loads(l)["i"]) for l in f}
    init, fn = (_init_nb, work_nb) if a.impl == "nb" else (None, work_py)
    with mp.get_context("spawn").Pool(a.workers, initializer=init) as pool, open(a.out, "a") as out:
        for c in a.c:
            t0 = time.time()
            idx = [i for i in range(a.n_inst) if (c, i) not in done]
            insts = [build_instance(a.n, c, i, opts) for i in idx]
            jobs = [(x["indptr"], x["indices"], a.steps_mult * a.n, x["seed"]) for x in insts]
            for i, r in zip(idx, pool.map(fn, jobs, chunksize=1)):
                r.update({"n": a.n, "c": c, "i": i, "budget": a.steps_mult * a.n, "impl": a.impl})
                out.write(json.dumps(r) + "\n")
            out.flush()
            print(f"n={a.n} c={c} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
