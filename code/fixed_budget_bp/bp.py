"""Reinforced belief propagation for 3-coloring (Algorithm 2 of the paper).

`_bp_batch_step` runs `batch_size` independent restarts of the same graph at once, as one tensor.
Each restart has its own random start and its own rate; the restarts never exchange information.
Written for a GPU, it also runs (slowly) on the CPU.
"""
import numpy as np


def _bp_batch_step(A_np, src_t, dst_t, reverse_t, rho_t, damping, max_iter, seed, batch_size, q, device,
                   tol=1e-7, freeze_converged=False, return_info=False, checkpoints=None):
    """Core batched BP+reinforcement loop. rho_t: scalar or (batch_size,) tensor
    (per-batch-element rho, for the reinforced variant's rho sub-restarts).

    Stopping rule.  By default (the rule used for every result in the paper)
    the whole batch stops at the first update at which EVERY run in it has a
    max message change below `tol`, or at `max_iter`; runs that converged
    earlier keep being updated until then.  With `freeze_converged=True` each
    run instead stops at its OWN first update below `tol` (its messages are
    frozen and its belief is read off at that iteration).  For rho=0 the two
    coincide up to the fixed point; for rho>0 the update operator changes with
    the iteration index, so they can differ.  `return_info=True` additionally
    returns (iterations used per run, converged-below-tol flag per run).
    `checkpoints` (sorted iteration counts <= max_iter, batch stopping only) additionally returns a dict
    {T: argmax decode (batch, n)} equal to the final decode of the same run with max_iter=T."""
    import torch
    n = A_np.shape[0]
    m2 = len(src_t)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    psi = torch.rand((batch_size, m2, q), generator=gen, device=device) * 0.2 + 0.9
    psi = psi * (1.0 / q)
    psi = psi + torch.randn((batch_size, m2, q), generator=gen, device=device) * 0.02
    psi = psi.clamp(min=1e-6)
    psi = psi / psi.sum(dim=-1, keepdim=True)

    eps = 1e-12
    if not torch.is_tensor(rho_t):
        rho_t = torch.full((batch_size,), rho_t, device=device)
    rho_bc = rho_t.view(batch_size, 1, 1)

    prev_belief_log = torch.full((batch_size, n, q), -float(np.log(q)), device=device)
    active = torch.ones(batch_size, dtype=torch.bool, device=device)
    iters_used = torch.zeros(batch_size, dtype=torch.long, device=device)
    converged = torch.zeros(batch_size, dtype=torch.bool, device=device)
    ckpt = {}
    ckpt_set = set(checkpoints or ())
    if ckpt_set and freeze_converged:
        raise ValueError("checkpoints are defined for batch stopping only")

    for t in range(1, max_iter + 1):
        logterm = torch.log(torch.clamp(1.0 - psi, min=eps))
        S = torch.zeros((batch_size, n, q), device=device)
        S.index_add_(1, dst_t, logterm)
        belief_log = S - torch.logsumexp(S, dim=-1, keepdim=True)
        if t in ckpt_set:
            ckpt[t] = belief_log.argmax(dim=-1)

        reinforce = rho_bc * t * belief_log
        new_log_msg = S[:, src_t, :] - logterm[:, reverse_t, :] + reinforce[:, src_t, :]
        new_log_msg = new_log_msg - torch.logsumexp(new_log_msg, dim=-1, keepdim=True)
        new_msg = torch.exp(new_log_msg)

        psi_damped = damping * psi + (1 - damping) * new_msg
        psi_damped = psi_damped / psi_damped.sum(dim=-1, keepdim=True)

        diff = (psi_damped - psi).abs().amax(dim=(1, 2))
        if freeze_converged:
            mask = active.view(-1, 1, 1)
            psi = torch.where(mask, psi_damped, psi)
            prev_belief_log = torch.where(mask, belief_log, prev_belief_log)
            iters_used = torch.where(active, torch.full_like(iters_used, t), iters_used)
            newly = active & (diff < tol)
            converged |= newly
            active = active & ~newly
            if not active.any():
                break
        else:
            psi = psi_damped
            prev_belief_log = belief_log
            iters_used.fill_(t)
            if (diff < tol).all():
                converged |= diff < tol
                break
            converged = diff < tol

    belief = torch.exp(prev_belief_log)  # (batch_size, n, q)
    if ckpt_set:
        final = prev_belief_log.argmax(dim=-1)
        for T in ckpt_set:          # the batch stopped before T: the decode no longer changes
            ckpt.setdefault(T, final)
        return belief, iters_used, converged, ckpt
    if return_info:
        return belief, iters_used, converged
    return belief
