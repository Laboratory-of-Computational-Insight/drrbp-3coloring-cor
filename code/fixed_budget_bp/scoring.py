"""Reading recorded runs (experiments/record_restarts.py output) and scoring a system on them.

A record is one graph: its rates in recorded order ("rho_values"), and for each iteration cap T
("passes"[str(T)]) the repair sweeps each restart's decode needs (0 = already proper, -1 = not within
the recorded ceiling).  Restarts are independent given the graph, so a system with any rate order,
K <= recorded restarts per rate, any recorded cap T and any P <= ceiling is scored exactly.
"""
import json
import os

import numpy as np


def rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def load(prefixes, dirs, ns=(250, 500, 1000, 2000, 4000, 8000)):
    """{(n, c): [record]} for the files <dir>/<prefix>_n<n>.jsonl, one record per graph (dedupe on graph seed)."""
    out, seen = {}, set()
    for pre in prefixes:
        for n in ns:
            for d in dirs:
                for r in rows(os.path.join(d, f"{pre}_n{n}.jsonl")):
                    key = (r["n"], r["c"], r["seed"])
                    if key in seen:
                        continue
                    seen.add(key)
                    out.setdefault((r["n"], r["c"]), []).append(r)
    return out


def attempt_indices(rec, rates, K):
    """Recorded attempt indices that realize the system's first K attempts.  The system cycles through
    `rates` in the given order; its j-th use of rate r is the j-th recorded attempt with rate r.  Attempts
    are independent given the graph, so this replays any rate order exactly."""
    rv = rec["rho_values"]
    L = len(rv)
    n_att = len(rec["passes"][str(rec["checkpoints"][0])])
    pos = []
    for r in rates:
        j = [i for i, x in enumerate(rv) if abs(x - r) <= 1e-12 + 1e-6 * r]
        if not j:
            return []
        pos.append(j[0])
    out = []
    for k in range(K):
        idx = pos[k % len(pos)] + (k // len(pos)) * L
        if idx >= n_att:
            break
        out.append(idx)
    return out


def first_success(rec, cfg):
    """1-based index (within the system's own attempt sequence) of the first success, 0 if none in K."""
    p = np.array(rec["passes"][str(cfg["T"])])
    idx = attempt_indices(rec, cfg["rates"], cfg["K"])
    for j, k in enumerate(idx):
        if 0 <= p[k] <= cfg["P"]:
            return j + 1
    return 0


def colored(rec, cfg):
    return first_success(rec, cfg) > 0
