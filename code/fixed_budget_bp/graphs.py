"""Planted 3-colorable random graphs and the per-graph data the solver uses.

The graph with index i at (N, c) under base seed s is generated from the PyTorch seed
    (1000003 s + 7919 N + 104729 round(1000 c) + 15485863 i) mod (2^31 - 1),
so any (N, c) cell can be regenerated on its own, and every method sees the same graphs.
"""
import numpy as np
import torch

from .repair import edge_arrays, to_csr


def create_planted_3col(n, c):
    """
    Planted 3-colorable graph: balanced partition into 3 classes of size ~n/3,
    cross-class edges only, edge probability p = 3c/(2n) so E[deg(v)] = c.

    Returns (assignment, adj_matrix): assignment is a 0-indexed color per vertex
    (torch.long, values in {0,1,2}), adj_matrix is a symmetric 0/1 torch tensor
    with zero diagonal.
    """
    base, rem = divmod(n, 3)
    sizes = [base + (1 if i < rem else 0) for i in range(3)]
    assignment = torch.cat([torch.full((sizes[i],), i, dtype=torch.long) for i in range(3)])
    assignment = assignment[torch.randperm(n)]

    p = 3.0 * c / (2.0 * n)
    diff_class = assignment.unsqueeze(1) != assignment.unsqueeze(0)
    upper = torch.triu(torch.bernoulli(torch.full((n, n), p)), diagonal=1)
    adj_matrix = (upper * diff_class.float())
    adj_matrix = adj_matrix + adj_matrix.t()
    adj_matrix.fill_diagonal_(0)

    return assignment, adj_matrix


def instance_seed(n, c, i, base_seed):
    """Deterministic per-graph seed, independent of which densities a run contains."""
    return (base_seed * 1_000_003 + n * 7_919 + int(round(c * 1000)) * 104_729 + i * 15_485_863) % (2 ** 31 - 1)


def make_instance(n, c, i, base_seed):
    """(planted coloring, dense adjacency) of graph i at (n, c)."""
    if 3.0 * c / (2.0 * n) > 1.0:
        raise ValueError(f"c={c} impossible for n={n} (edge probability > 1)")
    torch.manual_seed(instance_seed(n, c, i, base_seed))
    assignment, adj = create_planted_3col(n, c)
    return assignment.numpy(), adj.numpy()


def _build_directed_edges(A):
    """Directed edge list for BP: (src, dst, reverse), where edge reverse[e] is edge e reversed."""
    n = A.shape[0]
    iu, ju = np.nonzero(np.triu(A, k=1))
    src = np.concatenate([iu, ju])
    dst = np.concatenate([ju, iu])
    m2 = len(src)
    half = m2 // 2
    reverse = np.concatenate([np.arange(half, m2), np.arange(0, half)])
    return src, dst, reverse


def build_instance(n, c, i, opts):
    """Everything the solver needs for graph i at (n, c).  opts: {"base_seed": int, "device": str}."""
    planted, A = make_instance(n, c, i, opts["base_seed"])
    src, dst, rev = _build_directed_edges(A)
    indptr, indices = to_csr(A)
    eu, ev = edge_arrays(indptr, indices)
    dev = opts["device"]
    tl = lambda x: torch.as_tensor(x, device=dev, dtype=torch.long)
    return {"n": n, "c": c, "i": i, "A": A, "planted": planted,
            "seed": instance_seed(n, c, i, opts["base_seed"]), "m": len(eu),
            "n_directed": len(src), "src_t": tl(src), "dst_t": tl(dst), "rev_t": tl(rev),
            "indptr": indptr, "indices": indices, "eu": eu, "ev": ev, "eu_t": tl(eu), "ev_t": tl(ev)}
