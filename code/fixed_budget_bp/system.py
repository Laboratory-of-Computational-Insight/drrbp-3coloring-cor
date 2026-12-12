"""The fixed-budget system of the paper (Algorithm 1) and the per-restart recorder that produced its results.

SYSTEM: restart k (0-based) uses rate rates[k mod L]; every restart runs reinforced BP for at most T
iterations; its decode is repaired with at most P sweeps; the graph is colored if one of the K
restarts ends proper.  All restarts of a graph run together as one GPU batch (they are independent;
see bp.py), and the batch stops when every restart has converged or at T.
"""
import numpy as np
import torch

from .bp import _bp_batch_step
from .repair import passes_batch, repair_csr

SYSTEM = {"rates": [1e-4, 3e-4, 1e-2, 3e-5], "T": 1000, "P": 5, "K": 10}
DAMPING = 0.5
TOL = 1e-7
ARM_ID = 2          # constant term of the restart seed (kept so that the recorded runs are reproduced exactly)


def batch_seed(inst_seed, batch_index):
    """Seed of the random starts of the restarts in batch `batch_index` of a graph with seed `inst_seed`."""
    return (inst_seed * 31 + ARM_ID * 1_000_003 + batch_index * 97) % (2 ** 31 - 1)


def color_graph(inst, cfg=SYSTEM, device=None, tol=TOL):
    """Algorithm 1 on one graph (from graphs.build_instance), run the way the paper ran it: the K
    restarts as one batch, each decode at T repaired with at most P sweeps.  Returns
    (proper coloring, 0-based index of the first restart that gives one), or (None, None)."""
    dev = device or inst["src_t"].device
    K, L = cfg["K"], len(cfg["rates"])
    rho = torch.as_tensor([cfg["rates"][k % L] for k in range(K)], device=dev)
    _, _, _, ck = _bp_batch_step(inst["A"], inst["src_t"], inst["dst_t"], inst["rev_t"], rho, DAMPING, cfg["T"],
                                 seed=batch_seed(inst["seed"], 0), batch_size=K, q=3, device=dev, tol=tol,
                                 return_info=True, checkpoints=[cfg["T"]])
    decodes = ck[cfg["T"]].cpu().numpy()
    for k in range(K):
        col, _, legal = repair_csr(inst["indptr"], inst["indices"], inst["eu"], inst["ev"], decodes[k], cfg["P"])
        if legal:
            return col, k
    return None, None


# ------------------------------------------------------------------ per-restart recording (all reported results)
def _passes(inst, cols_np, pool, workers, max_passes=50):
    parts = [p for p in np.array_split(np.arange(len(cols_np)), max(1, min(len(cols_np), workers * 2))) if len(p)]
    jobs = [(inst["indptr"], inst["indices"], inst["eu"], inst["ev"], cols_np[p], max_passes) for p in parts]
    return np.concatenate(pool.map(passes_batch, jobs))


def run_arm_record(inst, rho_values, attempts, checkpoints, opts, pool):
    """Runs `attempts` restarts of one graph, restart k (0-based) with rate rho_values[k % L], and records
    for every restart and every iteration cap T in `checkpoints` the number of repair sweeps its decode at
    T needs (0 = already proper, -1 = not proper within opts["max_passes"] sweeps).  The system colors the
    graph iff some restart has 0 <= sweeps <= P at its cap T.  With several caps, any smaller budget can be
    scored offline on the same BP runs (used only to choose the budget on development graphs)."""
    dev = opts["device"]
    L = len(rho_values)
    chunk = max(1, min(opts.get("chunk") or 96, int(2.5e7 // max(inst["n_directed"], 1))))
    if attempts % L == 0:           # whole cycles: keep batches aligned to the cycle
        chunk = max(L, chunk // L * L)
    checkpoints = sorted(checkpoints)
    rec = {T: [] for T in checkpoints}
    iters, conv = [], []
    done = 0
    while done < attempts:
        bs = min(chunk, attempts - done)
        rho = torch.as_tensor([rho_values[(done + j) % L] for j in range(bs)], device=dev)   # restart k uses rate k mod L
        seed = batch_seed(inst["seed"], done // chunk)
        _, it, cv, ck = _bp_batch_step(
            inst["A"], inst["src_t"], inst["dst_t"], inst["rev_t"], rho, DAMPING, checkpoints[-1],
            seed=seed, batch_size=bs, q=3, device=dev, tol=opts["tol"], return_info=True, checkpoints=checkpoints)
        mp_ = opts.get("max_passes", 50)
        prev_cols, prev_p = None, None
        for T in checkpoints:
            cols = ck[T].cpu().numpy()
            if prev_cols is None:
                p = _passes(inst, cols, pool, opts["workers"], mp_)
            else:          # a decode unchanged since the previous cap needs no new repair
                p = prev_p.copy()
                changed = np.nonzero((cols != prev_cols).any(axis=1))[0]
                if len(changed):
                    p[changed] = _passes(inst, cols[changed], pool, opts["workers"], mp_)
            rec[T].append(p)
            prev_cols, prev_p = cols, p
        iters.append(it.cpu().numpy())
        conv.append(cv.cpu().numpy())
        done += bs
    return {"rho_values": list(rho_values), "attempts": attempts, "checkpoints": checkpoints,
            "passes": {str(T): np.concatenate(rec[T]).tolist() for T in checkpoints},
            "iters_mean": float(np.concatenate(iters).mean()), "conv_frac": float(np.concatenate(conv).mean())}
