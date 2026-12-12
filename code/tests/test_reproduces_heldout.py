"""
Re-runs the system on a sample of held-out graphs and checks it against the stored held-out records:
  1. the recorder (system.run_arm_record) gives the same per-restart repair-sweep counts as the stored run;
  2. Algorithm 1 for one graph (system.color_graph) colors a graph exactly when the stored record says the
     system colored it, and every coloring it returns is proper.

GPU floating-point reductions (atomic adds) are not bitwise deterministic, so re-runs differ in rare
restarts: re-running the original code on the RTX 3090 that produced the results reproduced 297 of 300
restarts exactly.  The test therefore requires the same outcome (colored or not) on every graph and the
same sweep count on at least 97% of the restarts:

  python tests/test_reproduces_heldout.py --n 250 --c 4.5 4.69 15 --graphs 10
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=250)
    p.add_argument("--c", type=float, nargs="+", default=[4.5, 4.69, 15.0])
    p.add_argument("--graphs", type=int, default=10, help="first graphs per density")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    import numpy as np
    import torch
    from fixed_budget_bp.graphs import build_instance
    from fixed_budget_bp.scoring import colored
    from fixed_budget_bp.system import SYSTEM, color_graph, run_arm_record

    stored = {}
    with open(os.path.join(HERE, "..", "results", "heldout", f"held10_n{a.n}.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            stored[(r["c"], r["i"])] = r
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    opts = {"device": dev, "tol": 1e-7, "base_seed": 10, "workers": a.workers, "chunk": 10, "max_passes": SYSTEM["P"]}
    same_restarts = restarts = same_out = n = 0
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for c in a.c:
            for i in range(a.graphs):
                ref = stored[(c, i)]
                inst = build_instance(a.n, c, i, opts)
                assert inst["seed"] == ref["seed"], "graph seed differs from the stored run"
                rec = run_arm_record(inst, SYSTEM["rates"], SYSTEM["K"], [SYSTEM["T"]], opts, pool)
                new, old = rec["passes"][str(SYSTEM["T"])], ref["passes"][str(SYSTEM["T"])]
                same_restarts += sum(x == y for x, y in zip(new, old))
                restarts += len(old)
                col, k = color_graph(inst, SYSTEM)
                if col is not None:
                    assert int((col[inst["eu"]] == col[inst["ev"]]).sum()) == 0, "returned coloring is not proper"
                same_out += (col is not None) == colored(ref, SYSTEM)
                n += 1
    print(f"device {dev}: same sweep count on {same_restarts}/{restarts} restarts; "
          f"same outcome (colored or not) on {same_out}/{n} graphs")
    if same_out != n or same_restarts < 0.97 * restarts:
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
