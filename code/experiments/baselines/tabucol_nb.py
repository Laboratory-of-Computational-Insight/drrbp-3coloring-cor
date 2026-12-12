"""
TabuCol for k = 3 (Hertz & de Werra 1987, with the Galinier & Hao 1999 tenure), compiled with numba.

State: a complete coloring with conflicts allowed.  Move: recolor one vertex that has a conflict.
  gamma[v, c] = number of neighbours of v colored c;  move gain = gamma[v, c] - gamma[v, color[v]].
Each iteration takes the best non-tabu move over all conflicting vertices (uniform tie-breaking);
a tabu move is allowed if it reaches fewer conflicts than the best seen so far (aspiration).
After moving v away from color a, (v, a) is tabu for rand(0..9) + floor(0.6 * #conflicting vertices)
iterations.  If every move is tabu, a random conflicting vertex gets a random other color.

Same algorithm as code/tabu.py (pure python), ported for speed.  The search runs in chunks so that a
wall-clock limit can be checked between chunks (numba code cannot read the clock).
"""
import time

import numpy as np
from numba import njit


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _init(indptr, indices, color, gamma, conf, pos):
    n = len(indptr) - 1
    for v in range(n):
        color[v] = np.random.randint(3)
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
def _set_conf(u, flag, conf, pos, nconf):
    if flag and pos[u] < 0:
        pos[u] = nconf
        conf[nconf] = u
        nconf += 1
    elif (not flag) and pos[u] >= 0:
        nconf -= 1
        last = conf[nconf]
        if last != u:
            conf[pos[u]] = last
            pos[last] = pos[u]
        pos[u] = -1
    return nconf


@njit(cache=True)
def _run(indptr, indices, color, gamma, tabu, conf, pos, nconf, f, best, it0, it1):
    """Iterations it0+1 .. it1.  Returns (f, best, nconf, last iteration done)."""
    it = it0
    while it < it1:
        if f == 0:
            return f, best, nconf, it
        it += 1
        bv, bc, bd, ties = -1, -1, 1 << 30, 0
        for idx in range(nconf):
            v = conf[idx]
            a = color[v]
            ga = gamma[v, a]
            for c in range(3):
                if c == a:
                    continue
                d = gamma[v, c] - ga
                if tabu[v, c] > it and f + d >= best:
                    continue
                if d < bd:
                    bv, bc, bd, ties = v, c, d, 1
                elif d == bd:
                    ties += 1
                    if np.random.random() * ties < 1.0:
                        bv, bc = v, c
        if bv < 0:
            bv = conf[np.random.randint(nconf)]
            a = color[bv]
            bc = (a + 1 + np.random.randint(2)) % 3
            bd = gamma[bv, bc] - gamma[bv, a]
        a = color[bv]
        color[bv] = bc
        tabu[bv, a] = it + np.random.randint(10) + int(0.6 * nconf)
        for k in range(indptr[bv], indptr[bv + 1]):
            u = indices[k]
            gamma[u, a] -= 1
            gamma[u, bc] += 1
            nconf = _set_conf(u, gamma[u, color[u]] > 0, conf, pos, nconf)
        nconf = _set_conf(bv, gamma[bv, bc] > 0, conf, pos, nconf)
        f += bd
        if f < best:
            best = f
    return f, best, nconf, it


def tabucol(indptr, indices, seed, max_iters, time_limit, chunk=200_000):
    """Returns dict(success, iters, seconds, best_conflicts, init_conflicts).  The clock starts after
    the CSR arrays are given (graph generation is not timed) and includes the random start."""
    indptr = np.ascontiguousarray(indptr, dtype=np.int64)
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    n = len(indptr) - 1
    t0 = time.perf_counter()
    _seed(seed % (2 ** 31 - 1))
    color = np.empty(n, np.int64)
    gamma = np.zeros((n, 3), np.int64)
    tabu = np.zeros((n, 3), np.int64)
    conf = np.empty(n, np.int64)
    pos = np.empty(n, np.int64)
    f, nconf = _init(indptr, indices, color, gamma, conf, pos)
    f0, best, it = f, f, 0
    while True:
        f, best, nconf, it = _run(indptr, indices, color, gamma, tabu, conf, pos, nconf, f, best,
                                  it, min(it + chunk, max_iters))
        el = time.perf_counter() - t0
        if f == 0 or it >= max_iters or el >= time_limit:
            break
    if f == 0:   # independent check
        assert not np.any(color[np.repeat(np.arange(n), np.diff(indptr))] == color[indices])
    return {"success": bool(f == 0), "iters": int(it), "seconds": round(el, 4),
            "best_conflicts": int(best), "init_conflicts": int(f0)}


def warmup():
    ip = np.array([0, 1, 2], np.int64)
    ix = np.array([1, 0], np.int64)
    tabucol(ip, ix, 1, 10, 1.0)
