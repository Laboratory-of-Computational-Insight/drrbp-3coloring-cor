"""
Run TabuCol (`tabucol_nb.py`), with --solver hea HEA (`hea_nb.py`), or with --solver head HEAD (`head_nb.py`) on the same seeded planted graphs as the system (same --base-seed), so
results are graph-for-graph paired with it.  One long run per graph, up to --time-limit seconds on one
core; the record keeps the time and iteration count at success, so any smaller time budget (e.g. the
system's own time per graph) can be scored offline.

  python experiments/baselines/run_tabucol.py --n 1000 --c 4.5 4.64 --n-inst 30 --time-limit 60 \
      --base-seed 10 --out results/heldout/tabu10_n1000.jsonl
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
    p.add_argument("--n-inst", type=int, default=30)
    p.add_argument("--time-limit", type=float, default=60.0, help="seconds per graph (one core)")
    p.add_argument("--max-iters", type=int, default=10 ** 10)
    p.add_argument("--base-seed", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--solver", choices=["tabucol", "hea", "head"], default="tabucol")
    p.add_argument("--head-iters", type=float, default=10.0, help="HEAD: TabuCol iterations per child = this x n")
    p.add_argument("--hea-L", type=float, default=10.0, help="HEA: TabuCol iterations per child = this x n")
    p.add_argument("--hea-pop", type=int, default=10, help="HEA: population size")
    p.add_argument("--out", required=True)
    return p.parse_args()


def _init_worker():
    import hea_nb
    import head_nb
    import tabucol_nb
    tabucol_nb.warmup()
    hea_nb.warmup()
    head_nb.warmup()


def work(args):
    """args = (indptr, indices, seed, max_iters, time_limit[, solver[, hea_L, hea_pop[, head_iters]]])."""
    import hea_nb
    import head_nb
    import tabucol_nb
    indptr, indices, seed, max_iters, tl = args[:5]
    if len(args) > 8 and args[5] == "head":
        n = len(indptr) - 1
        return head_nb.head(indptr, indices, seed, tl, iters=max(1, int(args[8] * n)))
    if len(args) > 5 and args[5] == "hea":
        L_mult, pop = (args[6], args[7]) if len(args) > 7 else (10.0, 10)
        n = len(indptr) - 1
        return hea_nb.hea(indptr, indices, seed, max_iters, tl, pop=pop, L=max(1, int(L_mult * n)))
    return tabucol_nb.tabucol(indptr, indices, seed, max_iters, tl)


def main():
    a = parse_args()
    from fixed_budget_bp.graphs import build_instance

    opts = {"device": "cpu", "base_seed": a.base_seed}
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(json.loads(l)["c"], json.loads(l)["i"]) for l in f}
    with mp.get_context("spawn").Pool(a.workers, initializer=_init_worker) as pool, open(a.out, "a") as out:
        for c in a.c:
            t0 = time.time()
            idx = [i for i in range(a.n_inst) if (c, i) not in done]
            insts = [build_instance(a.n, c, i, opts) for i in idx]
            jobs = [(x["indptr"], x["indices"], x["seed"] + 17, a.max_iters, a.time_limit, a.solver,
                     a.hea_L, a.hea_pop, a.head_iters) for x in insts]
            for i, x, r in zip(idx, insts, pool.map(work, jobs, chunksize=1)):
                r.update({"n": a.n, "c": c, "i": i, "seed": x["seed"], "m": x["m"], "time_limit": a.time_limit,
                          "solver": a.solver})
                if a.solver == "hea":
                    r.update({"hea_L": a.hea_L, "hea_pop": a.hea_pop})
                if a.solver == "head":
                    r.update({"head_iters": a.head_iters})
                out.write(json.dumps(r) + "\n")
            out.flush()
            print(f"n={a.n} c={c} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
