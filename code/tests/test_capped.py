"""
Checks that the per-restart recording replays the capped pipeline exactly:
  1. the decode recorded at a checkpoint T equals the decode of the same batch run with cap T;
  2. repair_passes_needed(...) = k  <=>  greedy repair with a cap of P sweeps succeeds exactly when 0 <= k <= P.
Runs on the CPU in a few seconds:  python tests/test_capped.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from fixed_budget_bp.bp import _bp_batch_step  # noqa: E402
from fixed_budget_bp.graphs import build_instance  # noqa: E402
from fixed_budget_bp.repair import repair_csr, repair_passes_needed  # noqa: E402


def main():
    opts = {"device": "cpu", "base_seed": 1}
    rng = np.random.default_rng(0)
    n_ckpt = n_rep = 0
    for c in (2.0, 3.0, 4.64, 6.0):
        inst = build_instance(120, c, 0, opts)
        rho = torch.tensor([0.0, 3e-5, 1e-3, 1e-1] * 3)
        caps = [30, 120, 360]
        _, _, _, ck = _bp_batch_step(inst["A"], inst["src_t"], inst["dst_t"], inst["rev_t"], rho, 0.5, caps[-1],
                                     seed=7, batch_size=12, q=3, device="cpu", tol=1e-7, return_info=True,
                                     checkpoints=caps)
        for T in caps:
            b = _bp_batch_step(inst["A"], inst["src_t"], inst["dst_t"], inst["rev_t"], rho, 0.5, T,
                               seed=7, batch_size=12, q=3, device="cpu", tol=1e-7)
            assert bool((b.argmax(-1) == ck[T]).all()), f"checkpoint mismatch c={c} T={T}"
            n_ckpt += 1
        for trial in range(100):
            col = rng.integers(0, 3, inst["n"]) if trial % 2 else ck[caps[-1]][trial % 12].numpy()
            k = repair_passes_needed(inst["indptr"], inst["indices"], inst["eu"], inst["ev"], col, 50)
            for P in (1, 2, 3, 5, 10, 50):
                _, _, legal = repair_csr(inst["indptr"], inst["indices"], inst["eu"], inst["ev"], col, P)
                assert legal == (0 <= k <= P), f"repair mismatch c={c} trial={trial} P={P} k={k}"
                n_rep += 1
    print(f"OK: {n_ckpt} checkpoint decodes identical; {n_rep} repair outcomes reproduced")


if __name__ == "__main__":
    main()
