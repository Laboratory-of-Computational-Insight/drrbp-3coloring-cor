"""
HEAD for k = 3: the hybrid evolutionary algorithm in duet of Moalic & Gondran (J. Heuristics 24 (2018) 1-24),
compiled with numba.  Population of two; each generation both parents are crossed both ways with GPX
(hea_nb._gpx), each child is improved by TabuCol for `iters` iterations (hea_nb._local_search, same TabuCol
as tabucol_nb.py) and the two children replace the parents.  Two elites: elite1 is the best coloring of the
current cycle; every `cycle` generations the older elite2 replaces parent 1, elite1 becomes elite2 and a new
cycle starts with elite1 reset to a fresh random coloring.  The original stops when the two parents are the
same partition; here, so that every run uses the whole time limit, both parents are then re-drawn at random.
Stops at a proper coloring or at the wall-clock limit.
"""
import time

import numpy as np
from numba import njit

from hea_nb import _gpx, _init_from, _local_search, _random_coloring
from tabucol_nb import _seed


@njit(cache=True)
def _same_partition(a, b):
    """True if colorings a and b induce the same partition (equal up to renaming colors)."""
    m = np.full(3, -1, np.int64)
    r = np.full(3, -1, np.int64)
    for v in range(len(a)):
        x, y = a[v], b[v]
        if m[x] < 0 and r[y] < 0:
            m[x] = y
            r[y] = x
        elif m[x] != y:
            return False
    return True


def head(indptr, indices, seed, time_limit, iters, cycle=10, max_gens=10 ** 12):
    """Returns dict(success, iters (generations), seconds, best_conflicts, init_conflicts, resets)."""
    indptr = np.ascontiguousarray(indptr, dtype=np.int64)
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    n = len(indptr) - 1
    t0 = time.perf_counter()
    _seed(seed % (2 ** 31 - 1))
    gamma = np.zeros((n, 3), np.int64)
    tabu = np.zeros((n, 3), np.int64)
    conf = np.empty(n, np.int64)
    pos = np.empty(n, np.int64)
    p1, p2, c1, c2 = (np.empty(n, np.int64) for _ in range(4))
    e1, e2 = np.empty(n, np.int64), np.empty(n, np.int64)
    big = np.iinfo(np.int64).max
    _random_coloring(p1)
    _random_coloring(p2)
    f0 = _init_from(indptr, indices, p1, gamma, conf, pos)[0]
    _random_coloring(e1)
    _random_coloring(e2)
    fe1 = fe2 = big
    best = big
    win = None
    gen = resets = 0
    while gen < max_gens and time.perf_counter() - t0 < time_limit:
        gen += 1
        _gpx(p1, p2, c1)
        _gpx(p2, p1, c2)
        f1 = _local_search(indptr, indices, c1, gamma, tabu, conf, pos, iters)
        if f1 == 0:
            win = c1
            break
        f2 = _local_search(indptr, indices, c2, gamma, tabu, conf, pos, iters)
        if f2 == 0:
            win = c2
            break
        p1, c1 = c1, p1
        p2, c2 = c2, p2
        best = min(best, f1, f2)
        if f1 <= fe1 or f2 <= fe1:
            src, fe1 = (p1, f1) if f1 <= f2 else (p2, f2)
            e1[:] = src
        if gen % cycle == 0:
            p1[:] = e2
            e2[:] = e1
            fe2 = fe1
            _random_coloring(e1)
            fe1 = big
        if _same_partition(p1, p2):
            resets += 1
            _random_coloring(p1)
            _random_coloring(p2)
    el = time.perf_counter() - t0
    if win is not None:
        assert not np.any(win[np.repeat(np.arange(n), np.diff(indptr))] == win[indices])
        best = 0
    return {"success": win is not None, "iters": int(gen), "seconds": round(el, 4),
            "best_conflicts": int(best), "init_conflicts": int(f0), "resets": int(resets)}


def warmup():
    ip = np.array([0, 1, 3, 4], np.int64)
    ix = np.array([1, 0, 2, 1], np.int64)
    head(ip, ix, 1, 1.0, 5, max_gens=3)
