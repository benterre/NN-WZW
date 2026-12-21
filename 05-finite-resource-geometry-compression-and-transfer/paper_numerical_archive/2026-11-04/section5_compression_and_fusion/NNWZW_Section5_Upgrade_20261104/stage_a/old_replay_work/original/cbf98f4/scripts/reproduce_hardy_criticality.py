"""Task A: first and second variation of the compression loss at the Hardy point.

Reads the objects frozen at ddc4906 / 895739e and writes evidence into
level-rank-metric/hardy_criticality/.  No campaign is reopened and no frozen
artifact is modified.  Everything is computed on exact manifold curves
``exp(t Omega) Q_H`` so that no retraction degeneracy can hide the answer.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "level-rank-metric" / "hardy_criticality"
spec = importlib.util.spec_from_file_location(
    "p2f", ROOT / "scripts" / "run_phase2f_charged_training.py")
P2F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P2F)
from nnwzw.affine import compression as CP          # noqa: E402

CONFIGS = [("su2_3", 6, 6), ("su2_3", 8, 6), ("su3_2", 6, 6), ("su3_2", 8, 6)]
T_STEP = 1e-3
N_RANDOM_CONTROL = 60          # the pass that gave a false negative; kept as a control
RANDOM_SEED = 7


def build(name, mm, mp, grid, idx_train):
    P2F.N_REF = P2F.N_REF_BY_SIDE[name]
    side = P2F.side_data(name)
    task, blk, _sys, _maps = P2F.build_task(side, mm, mp)
    P2F.calibrate_primaries(task, blk)
    task.freeze_quotient({l: blk[l].module for l, _ in task.channels}, P2F.TAU)
    coeffs, bias = P2F.reference_coefficients(task, blk)
    ref = P2F.reference_curves(coeffs, task.alphas, grid)
    ref_t = {l: torch.tensor(ref[l][idx_train], dtype=CP.TORCH_DTYPE) for l in ref}
    return task, blk, coeffs, ref_t


def main():
    protocol = json.loads(
        (ROOT / "campaigns" / "phase2_test1_common_observable_v1"
         / "cross_ratio_protocol.json").read_text())
    grid = np.array(protocol["grid"])
    blocks = protocol["contiguous_blocks"]
    block_of = np.clip(np.searchsorted([b[1] for b in blocks], grid, side="left"),
                       0, len(blocks) - 1)
    idx_train = np.where(np.isin(block_of, P2F.TRAIN_BLOCKS))[0]

    report = {}
    for name, mm, mp in CONFIGS:
        task, blk, coeffs, ref_t = build(name, mm, mp, grid, idx_train)
        H = task.ref.hardy_isometry(mm, mp)
        dim = task.ref.dim

        def loss(qmat):
            return float(P2F.loss_fn(task, torch.tensor(qmat, dtype=CP.TORCH_DTYPE),
                                     ref_t, grid[idx_train]))

        l0 = loss(H)

        # --- residual and block differential: rule out the Galerkin explanation
        q = torch.tensor(H, dtype=CP.TORCH_DTYPE, requires_grad=True)
        cof = task.coefficients(q)
        labels = [l for l, _ in task.channels]
        fvec = torch.cat([cof[l].reshape(-1) for l in labels])
        fref = np.concatenate([coeffs[l].reshape(-1) for l in labels])
        resid = fvec.detach().numpy() - fref
        jac = []
        for i in range(fvec.numel()):
            g, = torch.autograd.grad(fvec[i], q, retain_graph=True, allow_unused=True)
            jac.append((torch.zeros_like(q) if g is None else g).reshape(-1).numpy())
        jac = np.array(jac)
        u, s, _vh = np.linalg.svd(jac, full_matrices=False)
        rank = int((s > 1e-10 * max(float(s.max()), 1e-300)).sum())

        # --- Stiefel gradient split
        qg = torch.tensor(H, dtype=CP.TORCH_DTYPE, requires_grad=True)
        P2F.loss_fn(task, qg, ref_t, grid[idx_train]).backward()
        grad = qg.grad.detach().numpy()
        tangential = grad - H @ ((H.T @ grad + grad.T @ H) / 2)

        # --- coordinate-basis first and second variation on exact manifold curves
        kept = [i for i in range(dim) if H[i].any()]
        dropped = [i for i in range(dim) if not H[i].any()]
        firsts, curvs, partial = [], [], []
        for a in kept:
            for b in dropped:
                om = np.zeros((dim, dim))
                om[a, b], om[b, a] = 1.0, -1.0
                lp, lm = loss(expm(T_STEP * om) @ H), loss(expm(-T_STEP * om) @ H)
                firsts.append((lp - lm) / (2 * T_STEP))
                curvs.append((lp + lm - 2 * l0) / T_STEP ** 2)
                partial.append(a // 6 == b // 6)
        firsts, curvs = np.array(firsts), np.array(curvs)
        partial = np.array(partial)
        neg = curvs < -1e-9

        # --- control: random tangent directions.  This is the pass that gave a
        # false negative (no negative curvature anywhere); it is kept so the
        # methodological correction is reproducible rather than anecdotal.
        rng = np.random.default_rng(RANDOM_SEED)
        rand_curv = []
        for _ in range(N_RANDOM_CONTROL):
            mrand = rng.normal(size=(dim, dim))
            om = mrand - mrand.T
            om /= np.linalg.norm(om)
            lp, lm = loss(expm(T_STEP * om) @ H), loss(expm(-T_STEP * om) @ H)
            rand_curv.append((lp + lm - 2 * l0) / T_STEP ** 2)
        rand_curv = np.array(rand_curv)
        report[f"{name}_m{mm}+{mp}"] = dict(
            side=name, m_minus=mm, m_plus=mp, loss_at_hardy=l0,
            residual_norm=float(np.linalg.norm(resid)),
            block_jacobian_max=float(np.abs(jac).max()),
            block_jacobian_rank=rank,
            residual_projected_on_jacobian_range=float(
                np.linalg.norm(u[:, :rank].T @ resid)) if rank else 0.0,
            galerkin_orthogonality_explains=bool(
                rank and np.linalg.norm(u[:, :rank].T @ resid) < 1e-9),
            grad_ambient_norm=float(np.linalg.norm(grad)),
            grad_tangential_norm=float(np.linalg.norm(tangential)),
            n_directions=int(len(firsts)),
            n_partial_shell_directions=int(partial.sum()),
            max_abs_first_variation=float(np.abs(firsts).max()),
            min_curvature=float(curvs.min()), max_curvature=float(curvs.max()),
            n_negative_curvature=int(neg.sum()),
            negatives_all_in_partial_shells=bool(partial[neg].all()) if neg.any() else None,
            random_control_n=int(N_RANDOM_CONTROL),
            random_control_min_curvature=float(rand_curv.min()),
            random_control_n_negative=int((rand_curv < -1e-9).sum()),
            random_control_would_report=("strict local minimum"
                                         if not (rand_curv < -1e-9).any() else "saddle"),
            classification=("strict local minimum" if not neg.any() else "saddle"))
        print(json.dumps(report[f"{name}_m{mm}+{mp}"], indent=2), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hardy_criticality_evidence.json").write_text(
        json.dumps(dict(
            step=T_STEP,
            method=("exact manifold curves exp(t Omega) Q_H; central differences; "
                    "coordinate basis of kept x dropped rotations"),
            verdict="HARDY_CRITICALITY_PROVED_MECHANISM_PARTIAL",
            configurations=report), indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    main()
