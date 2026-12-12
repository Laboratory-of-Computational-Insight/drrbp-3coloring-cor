"""Fixed-budget reinforced belief propagation for planted 3-coloring (the algorithm of the paper).

    graphs.py   planted graphs G(N, p=3c/(2N), 3), seeded per (base seed, N, c, index)
    bp.py       reinforced BP (Algorithm 2); independent restarts run as one GPU batch
    repair.py   greedy conflict repair with at most P sweeps (Algorithm 3); numpy only
    system.py   the system (rates, T, P, K), Algorithm 1 for one graph, and the per-restart recorder
    scoring.py  reading recorded runs and deciding whether the system colored a graph

Nothing is imported here on purpose: CPU worker processes import only `repair` (numpy), never torch.
"""
