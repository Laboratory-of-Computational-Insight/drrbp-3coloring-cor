"""
HEA for k = 3: the hybrid evolutionary algorithm of Galinier & Hao (1999), compiled with numba.

Population of `pop` colorings, each first improved by TabuCol.  Each generation: two distinct random
parents -> GPX crossover (greedy partition crossover: for l = 0, 1, 2 take from parent l mod 2 its
largest color class among the still-unassigned vertices and give it color l; leftover vertices get random
colors) -> TabuCol for L iterations on the child -> the child replaces the worse parent.  Stops when a
coloring has no conflict or at the wall-clock limit.  TabuCol is the same code as tabucol_nb.py (same
tenure rand(0..9) + floor(0.6 * #conflicting vertices), aspiration, random move if all tabu); each call
starts with an empty tabu list, and returns its final coloring.  L = 10 n by default.
"""
import time

import numpy as np
from numba import njit

from tabucol_nb import _run, _seed, _set_conf


@njit(cache=True)
def _init_from(indptr, indices, color, gamma, conf, pos):
    n = len(indptr) - 1
    gamma[:, :] = 0
    for v in range(n):
        for k in range(indptr[v], indptr[v + 1]):
            gamma[v, color[indices[k]]] += 1
    nconf = 0
    f = 0
    for v in range(n):
        g = gamma[v, color[v]]
        f += g
        if g > 0:
            pos[v] = nconf
            conf[nconf] = v
            nconf += 1
        else:
            pos[v] = -1
    return f // 2, nconf


@njit(cache=True)
def _local_search(indptr, indices, color, gamma, tabu, conf, pos, L):
    """TabuCol for at most L iterations from `color` (modified in place).  Returns its conflicts."""
    f, nconf = _init_from(indptr, indices, color, gamma, conf, pos)
    tabu[:, :] = 0
    f, best, nconf, it = _run(indptr, indices, color, gamma, tabu, conf, pos, nconf, f, f, 0, L)
    return f


@njit(cache=True)
def _random_coloring(color):
    for v in range(len(color)):
        color[v] = np.random.randint(3)


@njit(cache=True)
def _gpx(p1, p2, child):
    n = len(child)
    rem = np.ones(n, np.bool_)
    for l in range(3):
        cnt = np.zeros(3, np.int64)
        for v in range(n):
            if rem[v]:
                cnt[p1[v] if l % 2 == 0 else p2[v]] += 1
        best, ties = 0, 0
        for c in range(3):
            if ties == 0 or cnt[c] > cnt[best]:
                best, ties = c, 1
            elif cnt[c] == cnt[best]:
                ties += 1
                if np.random.random() * ties < 1.0:
                    best = c
        for v in range(n):
            if rem[v] and (p1[v] if l % 2 == 0 else p2[v]) == best:
                child[v] = l
                rem[v] = False
    for v in range(n):
        if rem[v]:
            child[v] = np.random.randint(3)


@njit(cache=True)
def _pick_parents(pop):
    a = np.random.randint(pop)
    b = np.random.randint(pop - 1)
    if b >= a:
        b += 1
    return a, b


def hea(indptr, indices, seed, max_gens, time_limit, pop=10, L=None):
    """Returns dict(success, iters (generations), seconds, best_conflicts, init_conflicts)."""
    indptr = np.ascontiguousarray(indptr, dtype=np.int64)
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    n = len(indptr) - 1
    L = L or 10 * n
    t0 = time.perf_counter()
    _seed(seed % (2 ** 31 - 1))
    gamma = np.zeros((n, 3), np.int64)
    tabu = np.zeros((n, 3), np.int64)
    conf = np.empty(n, np.int64)
    pos = np.empty(n, np.int64)
    P = np.empty((pop, n), np.int64)
    fit = np.full(pop, np.iinfo(np.int64).max, np.int64)
    f0 = None
    win = -1
    gen = 0
    for j in range(pop):
        _random_coloring(P[j])
        if f0 is None:
            f0 = _init_from(indptr, indices, P[j], gamma, conf, pos)[0]
        fit[j] = _local_search(indptr, indices, P[j], gamma, tabu, conf, pos, L)
        if fit[j] == 0:
            win = j
            break
        if time.perf_counter() - t0 >= time_limit:
            break
    full = j == pop - 1
    child = np.empty(n, np.int64)
    if win < 0 and full and time.perf_counter() - t0 < time_limit:
        while gen < max_gens:
            gen += 1
            a, b = _pick_parents(pop)
            _gpx(P[a], P[b], child)
            fc = _local_search(indptr, indices, child, gamma, tabu, conf, pos, L)
            w = a if fit[a] >= fit[b] else b
            P[w] = child
            fit[w] = fc
            if fc == 0:
                win = w
                break
            if time.perf_counter() - t0 >= time_limit:
                break
    el = time.perf_counter() - t0
    if win >= 0:
        col = P[win]
        assert not np.any(col[np.repeat(np.arange(n), np.diff(indptr))] == col[indices])
    return {"success": bool(win >= 0), "iters": int(gen), "seconds": round(el, 4),
            "best_conflicts": int(fit.min()), "init_conflicts": int(f0)}


def warmup():
    ip = np.array([0, 1, 3, 4], np.int64)          # path on 3 vertices
    ix = np.array([1, 0, 2, 1], np.int64)
    hea(ip, ix, 1, 3, 1.0, pop=3, L=5)
