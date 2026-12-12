"""
Color one seeded planted graph with the paper's system (Algorithm 1) and report the result.

  python experiments/color_one_graph.py --n 2000 --c 4.69 --index 0 --base-seed 10

Prints whether a proper coloring was found, which restart found it, and the time taken.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--c", type=float, default=4.69)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--base-seed", type=int, default=10)
    p.add_argument("--device", default=None)
    a = p.parse_args()

    import torch
    from fixed_budget_bp.graphs import build_instance
    from fixed_budget_bp.system import SYSTEM, color_graph

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    inst = build_instance(a.n, a.c, a.index, {"base_seed": a.base_seed, "device": dev})
    t0 = time.time()
    col, k = color_graph(inst, SYSTEM)
    dt = time.time() - t0
    print(f"N={a.n} c={a.c} graph {a.index} (base seed {a.base_seed}), {inst['m']} edges, system {SYSTEM}")
    if col is None:
        print(f"not colored within the budget ({dt:.1f}s)")
    else:
        mono = int((col[inst['eu']] == col[inst['ev']]).sum())
        print(f"proper coloring found by restart {k + 1} of {SYSTEM['K']} ({mono} monochromatic edges, {dt:.1f}s)")


if __name__ == "__main__":
    main()
