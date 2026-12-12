"""
Petford--Welsh antivoter dynamics (antivoter.py), compiled with numba for wall-clock measurements.
Same algorithm and transition rule: from a uniformly random 3-coloring, repeatedly pick a uniformly random
bad vertex (one sharing its color with a neighbor) and give it color j with probability proportional to
4**(-s_j), s_j = number of its neighbors colored j; stop at a proper coloring or after max_steps steps.
Uses numba's NumPy RNG, so individual runs differ from the pure-Python version.
"""
import time

import numpy as np
from numba import njit


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _set_bad(u, flag, bad, pos, nbad):
    if flag and pos[u] < 0:
        pos[u] = nbad
        bad[nbad] = u
        nbad += 1
    elif (not flag) and pos[u] >= 0:
        nbad -= 1
        last = bad[nbad]
        if last != u:
            bad[pos[u]] = last
            pos[last] = pos[u]
        pos[u] = -1
    return nbad


@njit(cache=True)
def _run(indptr, indices, max_steps):
    n = len(indptr) - 1
    color = np.empty(n, np.int64)
    for v in range(n):
        color[v] = np.random.randint(3)
    cnt = np.zeros((n, 3), np.int64)
    maxdeg = 0
    for v in range(n):
        d = indptr[v + 1] - indptr[v]
        if d > maxdeg:
            maxdeg = d
        for k in range(indptr[v], indptr[v + 1]):
            cnt[v, color[indices[k]]] += 1
    pw = np.empty(maxdeg + 1)
    for k in range(maxdeg + 1):
        pw[k] = 4.0 ** (-k)
    bad = np.empty(n, np.int64)
    pos = np.full(n, -1, np.int64)
    nbad = 0
    for v in range(n):
        nbad = _set_bad(v, cnt[v, color[v]] > 0, bad, pos, nbad)
    for step in range(max_steps):
        if nbad == 0:
            return True, step, color
        v = bad[np.random.randint(nbad)]
        w0, w1, w2 = pw[cnt[v, 0]], pw[cnt[v, 1]], pw[cnt[v, 2]]
        r = np.random.random() * (w0 + w1 + w2)
        b = 0 if r < w0 else (1 if r < w0 + w1 else 2)
        a = color[v]
        if b == a:
            continue
        color[v] = b
        for k in range(indptr[v], indptr[v + 1]):
            u = indices[k]
            cnt[u, a] -= 1
            cnt[u, b] += 1
            nbad = _set_bad(u, cnt[u, color[u]] > 0, bad, pos, nbad)
        nbad = _set_bad(v, cnt[v, b] > 0, bad, pos, nbad)
    return nbad == 0, max_steps, color


def antivoter(indptr, indices, max_steps, seed):
    """Returns dict(success, steps, seconds)."""
    indptr = np.ascontiguousarray(indptr, dtype=np.int64)
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    t0 = time.perf_counter()
    _seed(seed % (2 ** 31 - 1))
    ok, steps, col = _run(indptr, indices, max_steps)
    el = time.perf_counter() - t0
    if ok:
        n = len(indptr) - 1
        assert not np.any(col[np.repeat(np.arange(n), np.diff(indptr))] == col[indices])
    return {"success": bool(ok), "steps": int(steps), "seconds": round(el, 4)}


def warmup():
    ip = np.array([0, 1, 3, 4], np.int64)
    ix = np.array([1, 0, 2, 1], np.int64)
    antivoter(ip, ix, 100, 1)
