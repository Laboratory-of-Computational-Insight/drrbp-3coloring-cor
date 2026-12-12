"""
Instance families other than the planted G(N, p, 3) model, for checking that the results are not an
artifact of that model.  Graph i of (family, n, param) is generated from its own seed, so every method
sees the same graphs.

  gnp  param c:  Erdos-Renyi G(n, c/n), NOT planted (3-colorable w.h.p. only below c ~ 4.69; a graph
                 nobody colors may be uncolorable)
  reg  param d:  random d-regular graph (networkx), NOT planted; d = 4, 5 are 3-colorable w.h.p.
                 (Shi & Wormald 2007; Diaz et al. 2008 for d = 5)
  flat param c:  Culberson-style flat 3-colorable graph: 3 equal classes, round(c n / 2) edges split
                 evenly over the 3 class pairs, and within each pair every vertex has the same degree up
                 to 1 (degree-flat, so no low-degree vertices to exploit); planted, harder than G(N,p,3)
"""
import networkx as nx
import numpy as np

from fixed_budget_bp.graphs import _build_directed_edges
from fixed_budget_bp.repair import edge_arrays, to_csr

FAMILY_ID = {"gnp": 1, "reg": 2, "flat": 3}


def other_seed(family, n, param, i, base_seed=10):
    return (base_seed * 1_000_003 + FAMILY_ID[family] * 2_750_159 + n * 7_919
            + int(round(param * 1000)) * 104_729 + i * 15_485_863) % (2 ** 31 - 1)


def _gnp(n, c, rng):
    m = rng.binomial(n * (n - 1) // 2, c / n)
    e = set()
    while len(e) < m:
        u = rng.integers(0, n, 2 * (m - len(e)) + 16)
        v = rng.integers(0, n, len(u))
        for a, b in zip(u, v):
            if a != b:
                e.add((min(a, b), max(a, b)))
                if len(e) == m:
                    break
    return np.array(sorted(e), dtype=np.int64).reshape(-1, 2)


def _flat_pair(A, B, m, rng):
    """m edges between vertex sets A and B, degrees within each side equal up to 1, no multi-edges."""
    sa = np.repeat(A, m // len(A))
    sa = np.concatenate([sa, rng.choice(A, m - len(sa), replace=False)])
    sb = np.repeat(B, m // len(B))
    sb = np.concatenate([sb, rng.choice(B, m - len(sb), replace=False)])
    rng.shuffle(sb)
    for _ in range(10_000):
        key = sa * (2 ** 32) + sb
        _, first = np.unique(key, return_index=True)
        dup = np.setdiff1d(np.arange(m), first)
        if len(dup) == 0:
            return np.stack([sa, sb], 1)
        other = rng.integers(0, m, len(dup))      # swap the B-endpoints of duplicates with random edges
        sb[dup], sb[other] = sb[other].copy(), sb[dup].copy()
    raise RuntimeError("could not remove multi-edges")


def _flat(n, c, rng):
    perm = rng.permutation(n)
    cls = [perm[k::3] for k in range(3)]
    M = int(round(c * n / 2))
    ms = [M // 3 + (1 if k < M % 3 else 0) for k in range(3)]
    e = np.concatenate([_flat_pair(cls[a], cls[b], ms[k], rng) for k, (a, b) in enumerate([(0, 1), (0, 2), (1, 2)])])
    planted = np.empty(n, np.int64)
    for k in range(3):
        planted[cls[k]] = k
    return np.sort(e, axis=1), planted


def make_other(family, n, param, i, base_seed=10):
    """(edge array (m, 2) with u < v, planted coloring or None, seed)."""
    s = other_seed(family, n, param, i, base_seed)
    rng = np.random.default_rng(s)
    planted = None
    if family == "gnp":
        e = _gnp(n, param, rng)
    elif family == "reg":
        g = nx.random_regular_graph(int(param), n, seed=s)
        e = np.sort(np.array(g.edges(), dtype=np.int64), axis=1)
    elif family == "flat":
        e, planted = _flat(n, param, rng)
        assert not np.any(planted[e[:, 0]] == planted[e[:, 1]])
    else:
        raise ValueError(family)
    return e, planted, s


def build_other(family, n, param, i, opts):
    """Same dict as fixed_budget_bp.graphs.build_instance, for an `other_graphs` family."""
    import torch
    e, planted, s = make_other(family, n, param, i, opts.get("base_seed", 10))
    A = np.zeros((n, n), np.float32)
    A[e[:, 0], e[:, 1]] = 1
    A[e[:, 1], e[:, 0]] = 1
    src, dst, rev = _build_directed_edges(A)
    indptr, indices = to_csr(A)
    eu, ev = edge_arrays(indptr, indices)
    dev = opts["device"]
    tl = lambda x: torch.as_tensor(x, device=dev, dtype=torch.long)
    return {"n": n, "c": param, "i": i, "A": A, "planted": planted, "seed": s, "m": len(eu),
            "n_directed": len(src), "src_t": tl(src), "dst_t": tl(dst), "rev_t": tl(rev),
            "indptr": indptr, "indices": indices, "eu": eu, "ev": ev, "eu_t": tl(eu), "ev_t": tl(ev)}
