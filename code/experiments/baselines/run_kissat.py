"""
CDCL baseline: Kissat on the direct SAT encoding of 3-coloring, on the same seeded
planted graphs as the system (same --base-seed), so results are graph-for-graph paired with it.

Encoding: variable x(v,k) for vertex v and color k in {0,1,2}; one "at least one color"
clause per vertex and one "not both k" clause per edge and color.  At-most-one clauses
are unnecessary (any color of a multi-colored vertex is proper).  One symmetry-breaking
unit clause fixes the color of a maximum-degree vertex.  Every SAT answer is checked.

  python experiments/baselines/run_kissat.py --n 2000 --c 4.64 --n-inst 30 --timeout 300 \
      --kissat /path/to/kissat --base-seed 10 --out results/heldout/sat10_n2000.jsonl

Kissat 4.0.4 (https://github.com/arminbiere/kissat), built with ./configure && make.

Light top-level imports only (spawn workers re-import this file).
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--c", type=float, nargs="+", required=True)
    p.add_argument("--n-inst", type=int, default=20)
    p.add_argument("--timeout", type=float, default=300.0, help="seconds per instance")
    p.add_argument("--kissat", required=True)
    p.add_argument("--base-seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", required=True)
    return p.parse_args()


def write_dimacs(path, n, eu, ev, fixed_vertex):
    var = lambda v, k: 3 * v + k + 1
    with open(path, "w") as f:
        f.write(f"p cnf {3 * n} {n + 3 * len(eu) + 1}\n")
        for v in range(n):
            f.write(f"{var(v, 0)} {var(v, 1)} {var(v, 2)} 0\n")
        for u, v in zip(eu.tolist(), ev.tolist()):
            for k in range(3):
                f.write(f"-{var(u, k)} -{var(v, k)} 0\n")
        f.write(f"{var(fixed_vertex, 0)} 0\n")


def solve(job):
    """Pool worker: (n, eu, ev, fixed_vertex, kissat, timeout) -> (status, seconds, proper)."""
    n, eu, ev, fixed_vertex, kissat, timeout = job
    with tempfile.TemporaryDirectory() as d:
        cnf = os.path.join(d, "g.cnf")
        write_dimacs(cnf, n, eu, ev, fixed_vertex)
        t0 = time.time()
        try:
            r = subprocess.run([kissat, "-q", f"--time={int(timeout)}", cnf], capture_output=True, text=True,
                               timeout=timeout + 30)
        except subprocess.TimeoutExpired:
            return "timeout", time.time() - t0, False
        dt = time.time() - t0
    if r.returncode == 20:
        return "unsat", dt, False          # impossible for a planted instance; would flag a bug
    if r.returncode != 10:
        return "timeout", dt, False
    lits = [int(x) for line in r.stdout.splitlines() if line.startswith("v") for x in line.split()[1:]]
    true_vars = np.array([x for x in lits if x > 0]) - 1
    color = np.full(n, -1)
    color[true_vars // 3] = true_vars % 3   # any true color of a vertex is proper
    proper = bool((color >= 0).all() and (color[eu] != color[ev]).all())
    return "sat", dt, proper


def main():
    a = parse_args()
    from fixed_budget_bp.graphs import build_instance

    opts = {"device": "cpu", "base_seed": a.base_seed}
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(json.loads(l)["c"], json.loads(l)["i"]) for l in f}
    kissat = os.path.expanduser(a.kissat)
    with mp.get_context("spawn").Pool(a.workers) as pool, open(a.out, "a") as out:
        for c in a.c:
            t0 = time.time()
            idx = [i for i in range(a.n_inst) if (c, i) not in done]
            insts = [build_instance(a.n, c, i, opts) for i in idx]
            jobs = [(a.n, x["eu"], x["ev"], int(np.argmax(np.diff(x["indptr"]))), kissat, a.timeout) for x in insts]
            for i, x, (status, dt, proper) in zip(idx, insts, pool.map(solve, jobs, chunksize=1)):
                out.write(json.dumps({"n": a.n, "c": c, "i": i, "seed": x["seed"], "m": x["m"], "status": status,
                                      "proper": proper, "seconds": round(dt, 3), "timeout": a.timeout}) + "\n")
            out.flush()
            print(f"n={a.n} c={c} done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
