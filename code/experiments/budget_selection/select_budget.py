"""
How the system's budget was chosen (development graphs only; not part of the method).

The development recording (base seed 8, experiments/scripts/development.sh) has, for every graph, 45
restarts covering ordinary BP and eight reinforcement rates (five restarts each), decodes at the caps
150, 300, 600, 1000, 2000, 3000, and the repair sweeps each decode needs (up to 20).  Any budget
(rate order, T, P, K) is scored exactly on these runs (fixed_budget_bp.scoring).  This script searches

    rate orders: every subset of up to 4 of the 9 rates, each rotation (which rate goes first)
    T in the recorded caps, P in {0, 1, 2, 3, 5, 10, 20}, K in 1..10

and keeps the budgets that at every N miss at most 1% of the graphs outside the window 4.3 <= c <= 4.9,
color at least 95% of every density there, and miss at most 3% of the window graphs.  The chosen
system is the cheapest of them (BP work K*T, then P, then number of rates).  It then checks that no
budget with less work, fewer iterations, fewer sweeps, no repair, no reinforcement or <= 2 rates passes.

  python experiments/budget_selection/select_budget.py          (a few minutes on one CPU core)
"""
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from fixed_budget_bp.scoring import load  # noqa: E402

DEV_DIR = os.path.join(HERE, "..", "..", "results", "development")
BAND = (4.3, 4.9)
POOLED_MAX, CELL_MIN, WINDOW_TOL = 0.01, 0.95, 0.03


def outside(c):
    return not (BAND[0] <= c <= BAND[1] + 1e-9)


def search(dev, K_max=10, P_grid=(0, 1, 2, 3, 5, 10, 20), max_size=4):
    """All budgets meeting the outside-window criteria, with their window miss rates."""
    rv = next(iter(dev.values()))[0]["rho_values"]
    L = len(rv)
    keys = sorted(dev)
    caps = sorted(set.intersection(*[set(int(t) for t in v[0]["passes"]) for v in dev.values()]))
    arr = {k: {T: np.array([r["passes"][str(T)] for r in dev[k]]) for T in caps} for k in keys}
    n_att = arr[keys[0]][caps[0]].shape[1]
    ns = sorted({n for n, _ in keys})
    out_keys = {n: [k for k in keys if k[0] == n and outside(k[1])] for n in ns}
    win_keys = [k for k in keys if not outside(k[1])]
    found = []
    for size in range(1, max_size + 1):
        for S0 in itertools.combinations(range(L), size):
            for rot in range(size):
                order = S0[rot:] + S0[:rot]
                seq = [order[k % size] + (k // size) * L for k in range(K_max)]
                seq = [x for x in seq if x < n_att]
                for T in caps:
                    for P in P_grid:
                        first = {}
                        for k in keys:
                            ok = arr[k][T][:, seq]
                            ok = (ok >= 0) & (ok <= P)
                            first[k] = np.where(ok.any(axis=1), ok.argmax(axis=1) + 1, 10 ** 6)
                        for K in range(1, len(seq) + 1):
                            good = True
                            for n in ns:
                                miss = [int((first[k] > K).sum()) for k in out_keys[n]]
                                tot = [len(first[k]) for k in out_keys[n]]
                                if sum(miss) > POOLED_MAX * sum(tot) or any(m > (1 - CELL_MIN) * t for m, t in zip(miss, tot)):
                                    good = False
                                    break
                            if good:
                                wmax = max(sum(int((first[k] > K).sum()) for k in win_keys if k[0] == n) /
                                           max(1, sum(len(first[k]) for k in win_keys if k[0] == n)) for n in ns)
                                cfg = {"rates": [rv[i] for i in order], "T": T, "P": P, "K": K}
                                found.append(((K * T, P, size), cfg, wmax))
    return found


def main():
    dev = load(("lean",), [DEV_DIR])
    print(f"development graphs: {sum(len(v) for v in dev.values())} in {len(dev)} (N, c) cells")
    ok = [f for f in search(dev) if f[2] <= WINDOW_TOL + 1e-12]
    best = min(ok, key=lambda f: f[0])
    print("chosen system:", best[1], "BP work K*T =", best[0][0], f"worst window miss rate {best[2]:.3f}")

    def cheapest(pred, label):
        s = [f for f in ok if pred(f[1])]
        print(f"  {label:<26}", "none passes" if not s else min(s, key=lambda f: f[0])[1])
    print("minimality checks (cheapest passing budget with each restriction):")
    cheapest(lambda c: c["K"] * c["T"] < best[0][0], "less BP work:")
    cheapest(lambda c: c["T"] < best[1]["T"], "fewer iterations:")
    cheapest(lambda c: c["P"] < best[1]["P"], "fewer repair sweeps:")
    cheapest(lambda c: c["P"] == 0, "no repair:")
    cheapest(lambda c: c["rates"] == [0.0], "ordinary BP only:")
    cheapest(lambda c: len(c["rates"]) <= 2, "at most two rates:")


if __name__ == "__main__":
    main()
