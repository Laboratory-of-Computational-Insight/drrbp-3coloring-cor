"""Greedy conflict repair (Algorithm 3 of the paper), on sparse neighbor lists.  Numpy only, so CPU
worker processes never load torch/CUDA.

A sweep visits the vertices in index order and moves a vertex to the color least used among its
neighbors (smallest index on ties) whenever that strictly reduces its number of conflicts; repair
stops after P sweeps or after a sweep that changes nothing.  It uses only the graph and the current
coloring.
"""
import numpy as np


def to_csr(A):
    """Dense 0/1 adjacency -> (indptr, indices) of the neighbor lists."""
    n = A.shape[0]
    rows, cols = np.nonzero(A)
    order = np.argsort(rows, kind="stable")
    rows, cols = rows[order], cols[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, rows + 1, 1)
    return np.cumsum(indptr), cols.astype(np.int64)


def edge_arrays(indptr, indices):
    """Undirected edge list (u < v) from CSR neighbor lists."""
    n = len(indptr) - 1
    src = np.repeat(np.arange(n), np.diff(indptr))
    keep = src < indices
    return src[keep], indices[keep]


def count_conflicts_csr(eu, ev, colors):
    return int((colors[eu] == colors[ev]).sum())


def repair_csr(indptr, indices, eu, ev, colors, max_passes=50):
    """Sequential greedy conflict repair with at most `max_passes` sweeps.

    Returns (final_colors, legal_after_first_sweep, legal_at_end).
    """
    colors = colors.copy()
    n = len(indptr) - 1
    legal_first = None
    for p in range(max_passes):
        improved = False
        for v in range(n):
            lo, hi = indptr[v], indptr[v + 1]
            if lo == hi:
                continue
            counts = np.bincount(colors[indices[lo:hi]], minlength=3)
            best = int(np.argmin(counts))
            if counts[best] < counts[colors[v]]:
                colors[v] = best
                improved = True
        if p == 0:
            legal_first = count_conflicts_csr(eu, ev, colors) == 0
        if not improved:
            break
    if legal_first is None:  # max_passes == 0
        legal_first = count_conflicts_csr(eu, ev, colors) == 0
    return colors, legal_first, count_conflicts_csr(eu, ev, colors) == 0


def repair_passes_needed(indptr, indices, eu, ev, colors, max_passes=50):
    """Same sweeps as `repair_csr`; returns how many sweeps it took to reach a proper coloring:
    0 if `colors` is already proper, k in 1..max_passes if proper after the k-th sweep, -1 otherwise.
    (Once proper, further sweeps change nothing, so 'success with a cap of P sweeps' = 0 <= k <= P.)"""
    if count_conflicts_csr(eu, ev, colors) == 0:
        return 0
    colors = colors.copy()
    n = len(indptr) - 1
    for p in range(1, max_passes + 1):
        improved = False
        for v in range(n):
            lo, hi = indptr[v], indptr[v + 1]
            if lo == hi:
                continue
            counts = np.bincount(colors[indices[lo:hi]], minlength=3)
            best = int(np.argmin(counts))
            if counts[best] < counts[colors[v]]:
                colors[v] = best
                improved = True
        if count_conflicts_csr(eu, ev, colors) == 0:
            return p
        if not improved:
            return -1
    return -1


def passes_batch(args):
    """Pool worker: repair sweeps needed by each candidate coloring in `cands` (k, n)."""
    indptr, indices, eu, ev, cands, max_passes = args
    return np.array([repair_passes_needed(indptr, indices, eu, ev, c, max_passes) for c in cands], dtype=np.int16)


def check_candidates(args):
    """Pool worker: repair each candidate coloring in `cands` (k, n).  Returns two bool arrays (k,):
    legal after one sweep, legal after up to `max_passes` sweeps (and the repaired colorings when
    `want_colors` is set)."""
    indptr, indices, eu, ev, cands, max_passes, want_colors = args
    k = cands.shape[0]
    first = np.zeros(k, dtype=bool)
    final = np.zeros(k, dtype=bool)
    out = np.empty_like(cands) if want_colors else None
    for j in range(k):
        col, lf, le = repair_csr(indptr, indices, eu, ev, cands[j], max_passes)
        first[j], final[j] = lf, le
        if want_colors:
            out[j] = col
    return first, final, out
