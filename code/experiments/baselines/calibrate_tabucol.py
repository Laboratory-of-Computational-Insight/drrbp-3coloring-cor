"""
Throughput calibration for the CPU baselines: TabuCol iterations per second per run when w runs share
the machine, for w = 1 (alone) up to the concurrency used in the experiments.  Uses hard graphs on which
TabuCol does not finish (N = 4000, c = 4.64), so every run lasts the full --seconds.  Also records the
machine load and the other processes using CPU at the start of each level.

  python experiments/baselines/calibrate_tabucol.py --levels 1 4 8 12 16 --seconds 20 \
      --out results/cor/calib_tabucol.jsonl
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_tabucol import _init_worker, work  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=4000)
    p.add_argument("--c", type=float, default=4.64)
    p.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8, 12, 16])
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--repeats", type=int, default=2, help="rounds per level (different graphs)")
    p.add_argument("--base-seed", type=int, default=10)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from fixed_budget_bp.graphs import build_instance

    n_graphs = max(a.levels) * a.repeats
    insts = [build_instance(a.n, a.c, i, {"device": "cpu", "base_seed": a.base_seed}) for i in range(n_graphs)]
    with open(a.out, "a") as out:
        for w in a.levels:
            with mp.get_context("spawn").Pool(w, initializer=_init_worker) as pool:
                for rep in range(a.repeats):
                    load = os.getloadavg()
                    top = subprocess.run("ps -eo pcpu,comm --sort=-pcpu | head -8", shell=True,
                                         capture_output=True, text=True).stdout
                    idx = [(rep * w + j) % n_graphs for j in range(w)]
                    jobs = [(insts[i]["indptr"], insts[i]["indices"], insts[i]["seed"] + 17, 10 ** 12, a.seconds)
                            for i in idx]
                    t0 = time.time()
                    res = pool.map(work, jobs, chunksize=1)
                    rates = [r["iters"] / r["seconds"] for r in res]
                    rec = {"n": a.n, "c": a.c, "workers": w, "rep": rep, "graphs": idx, "seconds": a.seconds,
                           "iters_per_s": rates, "median_iters_per_s": sorted(rates)[len(rates) // 2],
                           "any_success": any(r["success"] for r in res), "wall": round(time.time() - t0, 2),
                           "loadavg_before": load, "top_before": top}
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    print(f"workers={w} rep={rep} median it/s={rec['median_iters_per_s']:.0f}", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
