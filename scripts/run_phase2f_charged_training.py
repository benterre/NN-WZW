"""Phase 2f: charged finite-resource CAR compression and training (gates T1-T13).

The physical target is the *exact affine-sewn block* certified in Phase 2e.  A
trainable one-particle projector is a compression of that theory through second
quantisation, never a fitted output layer: the only thing training can change is
the isometry ``Q_theta``, and the block is read off the compressed Gram matrices.
"""
from __future__ import annotations

import csv
import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from nnwzw.affine import compression as CP
from nnwzw.affine.algebra import SLN
from nnwzw.affine.sewing import (SewnBlock, hermitian_generators, hermitian_mixing,
                                 intertwiner, orthonormal_rep)
from nnwzw.blocks import kz
from nnwzw.blocks import transport as TR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "level-rank-metric" / "phase2f_charged_training"
T1DIR = ROOT / "campaigns" / "phase2_test1_common_observable_v1"

# ---------------- preregistered, fixed before any training run ---------------
WIDTH_REF = 4                       # L_ref = 12 * WIDTH_REF = 48
N_REF = 3                           # descendant cutoff of reference AND compression
N_REF_BY_SIDE = {"su2_3": 3, "su3_2": 2}
RANKS_BY_SIDE = {"su2_3": [(6, 6), (8, 6), (10, 6)], "su3_2": [(6, 6), (8, 6)]}
# su(3)_2 has eight generators, so a grade costs ~6x more words; its budget is
# reduced accordingly, and the reduction is preregistered here, not chosen later.
STEPS_BY_SIDE = {"su2_3": 250, "su3_2": 150}
SEEDS_BY_SIDE = {"su2_3": [0, 1, 2], "su3_2": [0, 1]}
TAU = 1e-9                          # Phase 2e hard rank threshold (reference modules)
# Readout regularisation of the compressed contraction D^T G^+ C.  The canonical
# Hardy truncation sits exactly on the boundary where several descendant words
# become null, so the Moore-Penrose contraction is singular there (block error
# ~ eps^-2 under a perturbation of size eps).  TAU_READOUT is the smallest value
# on the pre-training scan {1e-8, 1e-6, 1e-4, 1e-2} for which the readout is
# Lipschitz in theta AND the gauge-null certificate holds to machine precision.
# The SAME readout is applied to the reference, so every arm shares one target.
TAU_READOUT = 1e-2
TRAIN_BLOCKS = [0, 1, 3]            # frozen contiguous cross-ratio blocks
HELDOUT_BLOCKS = [2, 4]
STEPS = 250
LR = 0.03
SEEDS = [0, 1, 2]
ORACLE_STEPS = 250
ORACLE_SEEDS = [0, 1, 2]
INIT_NOISE = 0.2                    # Hardy-anchored restarts, in Frobenius units
HIDDEN = 32
REAL_GRASSMANNIAN = True            # reference symbols are real; Q is taken real


def wjson(p, o):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=2, sort_keys=True) + "\n")


def wcsv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [dict(empty=1)]
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------- side set-up
def side_data(name):
    if name == "su2_3":
        alg, level = SLN(2), 3
        ext = [alg.defining_rep()] * 2 + [alg.sym2_rep()] * 2
        channels = [("j=0", alg.wedge2_rep()), ("j=1", alg.sym2_rep())]
        frozen = [kz.su2_generators(1)] * 2 + [kz.su2_generators(2)] * 2
        dims = [2, 2, 3, 3]
        spectator = {"j=0": ("sym", 3), "j=1": ("anti", 3)}
    else:
        alg, level = SLN(3), 2
        ext = [alg.defining_rep()] * 2 + [alg.wedge2_rep()] * 2
        channels = [("3bar", alg.wedge2_rep()), ("6", alg.sym2_rep())]
        frozen = [kz.su3_generators(False)] * 2 + [kz.su3_generators(True)] * 2
        dims = [3, 3, 3, 3]
        spectator = {"3bar": ("sym", 2), "6": ("anti", 2)}
    return dict(name=name, alg=alg, level=level, ext=ext, channels=channels,
                frozen=frozen, dims=dims, spectator=spectator)


def basis_maps(alg, reps, frozen):
    mix = hermitian_mixing(alg)
    out = []
    for rep, fz in zip(reps, frozen):
        lmat = intertwiner(hermitian_generators(rep, mix), fz)
        _, ell = orthonormal_rep(rep)
        out.append(lmat @ ell)
    return out


def flavour(su2_i, su3_r):
    return 3 * su2_i + su3_r


def primary_terms(alg_n, rep, spec):
    """Charge-2 primary multiplet as fermion pairs on ``C^6 = C^2 (x) C^3``.

    Two fermions in the same mode are totally antisymmetric, so a symmetric
    channel rep must be paired with an antisymmetric spectator in the other
    factor and vice versa.  The spectator is a fixed vector: it carries the
    quantum numbers of the commutant and never enters the block.
    """
    kind, other_n = spec
    if kind == "sym":
        spect = [((0, 0), 1.0)] if other_n == 3 else [((0, 0), 1.0)]
    else:
        spect = ([((0, 1), 1.0), ((1, 0), -1.0)] if other_n == 3
                 else [((0, 1), 1.0), ((1, 0), -1.0)])
    # embedding of the channel rep inside the tensor square of its defining rep
    n = alg_n
    cols = []
    for i in range(n):
        for j in range(i, n):
            if i == j:
                if rep.label == "wedge2":
                    continue
                cols.append({(i, i): 1.0})
            else:
                cols.append({(i, j): 1.0,
                             (j, i): 1.0 if rep.label == "sym2" else -1.0})
    terms = []
    for col in cols:
        entry = []
        for (x1, x2), cx in col.items():
            for (y1, y2), cy in spect:
                if alg_n == 2:
                    fa, fb = flavour(x1, y1), flavour(x2, y2)
                else:
                    fa, fb = flavour(y1, x1), flavour(y2, x2)
                entry.append((fa, fb, cx * cy))
        terms.append(entry)
    return terms


def build_task(side, m_minus, m_plus):
    alg, level = side["alg"], side["level"]
    maps = basis_maps(alg, side["ext"], side["frozen"])
    sys_ = kz.kz_system(side["frozen"], side["dims"],
                        float(level + alg.dual_coxeter))
    bas = sys_["basis"]
    blocks, phi, alphas, ccov, dcov, prim = {}, {}, {}, {}, {}, {}
    for label, rep in side["channels"]:
        blk = SewnBlock(alg, level, rep, side["ext"], N_REF, TAU, name=label)
        blocks[label] = blk
        alphas[label] = blk.alpha
        ccov[label] = blk.ccov
        dcov[label] = blk.dcov
        shape = blk.tensors[0].shape
        cols = []
        for idx in range(int(np.prod(shape))):
            e = np.zeros(int(np.prod(shape)))
            e[idx] = 1.0
            t = e.reshape(shape)
            tt = np.einsum("pa,qb,rc,sd,pqrs->abcd",
                           *[np.linalg.inv(m).T for m in
                             (maps[2], maps[3], maps[0], maps[1])], t)
            # to_basis keeps the (mu3, mu4, mu1, mu2) order; the frozen singlet
            # basis is built on (mu1, mu2, mu3, mu4)
            cols.append(bas.conj().T @ np.einsum("cdab->abcd", tt).reshape(-1))
        phi[label] = np.real(np.array(cols).T)
        prim[label] = primary_terms(alg.n, rep, side["spectator"][label])
    task = CP.CompressedTask(alg, level, side["ext"], side["channels"], WIDTH_REF,
                             N_REF, m_minus, m_plus, prim, phi, alphas, TAU_READOUT)
    task.ccov, task.dcov = ccov, dcov
    return task, blocks, sys_, maps


def reference_coefficients(task, blk):
    """Exact affine module read out through the *same* regularised contraction."""
    out, bias = {}, {}
    for label, _rep in task.channels:
        mod = blk[label].module
        certified = np.array([task.phi[label].numpy() @ t.reshape(-1).real
                              for t in blk[label].tensors])
        soft = []
        for n in range(task.n_max + 1):
            g = torch.tensor(mod.gram(n), dtype=CP.TORCH_DTYPE)
            c = torch.tensor(np.real(blk[label].ccov[n]).reshape(g.shape[0], -1),
                             dtype=CP.TORCH_DTYPE)
            d = torch.tensor(np.real(blk[label].dcov[n]).reshape(g.shape[0], -1),
                             dtype=CP.TORCH_DTYPE)
            y = CP.tikhonov_pinv_apply(g, c, TAU_READOUT)
            soft.append(task.phi[label].numpy() @ (d.T @ y).reshape(-1).numpy())
        soft = np.array(soft)
        out[label] = soft
        bias[label] = float(np.abs(soft - certified).max()
                            / max(np.abs(certified).max(), 1e-300))
    return out, bias


def calibrate_primaries(task, blocks):
    """Fix the primary normalisation once, from the reference theory."""
    q = torch.tensor(task.ref.hardy_isometry(task.m_minus, task.m_plus),
                     dtype=CP.TORCH_DTYPE)
    scale, checks = {}, {}
    for label, rep in task.channels:
        prim = task.primaries(q, label)
        g0 = (torch.stack(prim) @ torch.stack(prim).T).numpy()
        target = np.array([[float(v) for v in r] for r in rep.gram])
        s = float(np.sqrt(target[0, 0] / g0[0, 0]))
        scale[label] = s
        checks[label] = float(np.abs(g0 * s * s - target).max()
                              / max(np.abs(target).max(), 1e-300))
    task._primary_scale = scale
    task._primary_trace = {
        label: torch.tensor(
            float(np.trace(np.array([[float(v) for v in r] for r in rep.gram]))),
            dtype=CP.TORCH_DTYPE)
        for label, rep in task.channels}
    return scale, checks


def reference_curves(coeffs, alphas, xs):
    out = {}
    for label, coeff in coeffs.items():
        a = float(alphas[label])
        out[label] = np.array([[x ** (a + n) for n in range(len(coeff))]
                               for x in xs]) @ coeff
    return out


# ------------------------------------------------------------- parameterisations
class DirectGrassmann(torch.nn.Module):
    """Optimise the isometry itself: ``Q = Y (Y^T Y)^{-1/2}``."""

    def __init__(self, ambient, m, init, seed, noise=0.1):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        y = torch.tensor(init, dtype=CP.TORCH_DTYPE) + noise * torch.randn(
            ambient, m, generator=g, dtype=CP.TORCH_DTYPE)
        self.y = torch.nn.Parameter(y)

    def forward(self):
        return CP.stiefel(self.y)

    @property
    def n_parameters(self):
        return self.y.numel()


class O9Network(torch.nn.Module):
    """The declared O9 family: a small MLP emits ``B``, then ``Q = exp(A)[:, :m]``.

    ``A = [[0, -B^T], [B, 0]]`` is antisymmetric, so ``exp(A)`` is orthogonal for
    every parameter value and CAR stays exact; the network output is what moves
    the subspace.  A real chart is used because every reference symbol is real.
    """

    def __init__(self, ambient, m, hidden, seed, init_basis, init_scale=0.0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.L, self.m = ambient, m
        n_out = (ambient - m) * m
        self.register_buffer("x_in", torch.randn(8, generator=g, dtype=CP.TORCH_DTYPE))
        self.register_buffer("q0", torch.tensor(init_basis, dtype=CP.TORCH_DTYPE))
        self.w1 = torch.nn.Parameter(torch.randn(8, hidden, generator=g,
                                                 dtype=CP.TORCH_DTYPE) / np.sqrt(8))
        self.b1 = torch.nn.Parameter(torch.zeros(hidden, dtype=CP.TORCH_DTYPE))
        self.w2 = torch.nn.Parameter(torch.randn(hidden, n_out, generator=g,
                                                 dtype=CP.TORCH_DTYPE)
                                     / np.sqrt(hidden) * 0.1)
        self.b2 = torch.nn.Parameter(torch.zeros(n_out, dtype=CP.TORCH_DTYPE))
        with torch.no_grad():
            nrm = float(self.b_matrix().norm())
            if nrm > 0:
                self.w2.mul_(init_scale / nrm)   # matched initialisation budget

    def b_matrix(self):
        h = torch.tanh(self.x_in @ self.w1 + self.b1)
        return (h @ self.w2 + self.b2).reshape(self.L - self.m, self.m)

    def forward(self):
        b = self.b_matrix()
        a = torch.zeros(self.L, self.L, dtype=CP.TORCH_DTYPE)
        a[self.m:, :self.m] = b
        a[:self.m, self.m:] = -b.T
        u = torch.matrix_exp(a)
        return self.q0 @ u[:, :self.m]

    @property
    def n_parameters(self):
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------------- training
def evaluate(task, qmat, ref, xs_all, idx_train, idx_held):
    coeffs = task.coefficients(qmat)
    pred = task.block(coeffs, xs_all)
    num_t = num_h = den_t = den_h = 0.0
    parts = {}
    for label in ref:
        p = pred[label].detach().numpy()
        r = ref[label]
        num_t += float(np.sum((p[idx_train] - r[idx_train]) ** 2))
        den_t += float(np.sum(r[idx_train] ** 2))
        num_h += float(np.sum((p[idx_held] - r[idx_held]) ** 2))
        den_h += float(np.sum(r[idx_held] ** 2))
        parts[label] = p
    return (np.sqrt(num_t / den_t), np.sqrt(num_h / den_h), parts)


def loss_fn(task, qmat, ref_t, xs_train):
    coeffs = task.coefficients(qmat)
    pred = task.block(coeffs, xs_train)
    num = sum(((pred[l] - ref_t[l]) ** 2).sum() for l in ref_t)
    den = sum((ref_t[l] ** 2).sum() for l in ref_t)
    return num / den


def train(task, model, ref, xs_all, idx_train, idx_held, steps, lr):
    ref_t = {l: torch.tensor(ref[l][idx_train], dtype=CP.TORCH_DTYPE) for l in ref}
    xs_train = xs_all[idx_train]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    history = []
    best = (np.inf, None)
    for step in range(steps):
        opt.zero_grad()
        q = model()
        loss = loss_fn(task, q, ref_t, xs_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        v = float(loss.detach())
        history.append(v)
        if v < best[0]:
            with torch.no_grad():
                best = (v, model().detach().clone())
    tr, he, _ = evaluate(task, best[1], ref, xs_all, idx_train, idx_held)
    return dict(train_error=tr, heldout_error=he, q=best[1],
                final_loss=float(np.sqrt(best[0])), steps=steps,
                wall_time=time.time() - t0, history=history[::20])


# --------------------------------------------------------------- diagnostics
def affine_violation(task, qmat):
    """How badly the compressed symbols break the affine relations (T2).

    The informative relation is the mixed-mode one, ``[A^g_{-p}, A^h_{+p}]``,
    because it is the one that carries the central term.  Same-sign modes are
    *not* used: at small windows both sides of that relation vanish identically,
    which would report a spurious zero residual.  Pairs where both sides vanish
    are skipped and counted rather than scored.
    """
    alg = task.alg
    q = qmat.detach().numpy()
    modes = list(range(1, task.n_max + 1))
    full = {(g, p): task.ref.symbol(task.gmats[g], p)
            for g in range(alg.dim) for p in list(modes) + [-p for p in modes] + [0]}
    comp = {k: q.T @ v @ q for k, v in full.items()}
    pmat = np.zeros((task.m, task.m))
    pmat[:task.m_minus, :task.m_minus] = np.eye(task.m_minus)
    idm = np.eye(task.m)
    worst_struct, worst_central, skipped, scored = 0.0, 0.0, 0, 0
    for g in range(alg.dim):
        for h in range(alg.dim):
            for p in modes:
                a, b = comp[(g, -p)], comp[(h, p)]
                comm = a @ b - b @ a
                pred = np.zeros_like(comm)
                for cidx, coef in alg.bracket(g, h):
                    pred = pred + float(coef) * comp[(cidx, 0)]
                scale = max(np.abs(comm).max(), np.abs(pred).max())
                if scale < 1e-12:
                    skipped += 1
                    continue
                scored += 1
                worst_struct = max(worst_struct,
                                   float(np.abs(comm - pred).max() / scale))
                # compressed Schwinger term against the exact level
                sch = (np.trace(pmat @ a @ (idm - pmat) @ b)
                       - np.trace(pmat @ b @ (idm - pmat) @ a))
                target = task.level * (-p) * float(alg.trace_form(g, h))
                if abs(target) > 1e-12:
                    worst_central = max(worst_central,
                                        abs(float(sch) - target) / abs(target))
    return dict(structure_relative_residual=worst_struct,
                central_relative_residual=worst_central,
                relations_scored=scored, relations_vacuous=skipped,
                isometry_residual=float(np.abs(q.T @ q - np.eye(task.m)).max()))


def gauge_null(task, qmat, ref, xs, seed=0):
    """T3: internal rotations of the sea and particle blocks change nothing."""
    g = torch.Generator().manual_seed(seed)
    u = torch.zeros(task.m, task.m, dtype=CP.TORCH_DTYPE)
    for lo, hi in ((0, task.m_minus), (task.m_minus, task.m)):
        a = torch.randn(hi - lo, hi - lo, generator=g, dtype=CP.TORCH_DTYPE)
        u[lo:hi, lo:hi] = torch.matrix_exp(a - a.T)
    q2 = qmat @ u
    p1 = (qmat[:, :task.m_minus] @ qmat[:, :task.m_minus].T).detach().numpy()
    p2 = (q2[:, :task.m_minus] @ q2[:, :task.m_minus].T).detach().numpy()
    b1 = task.block(task.coefficients(qmat), xs)
    b2 = task.block(task.coefficients(q2), xs)
    dev = max(float(torch.max(torch.abs(b1[l] - b2[l]))) for l in b1)
    scale = max(float(torch.max(torch.abs(b1[l]))) for l in b1)
    return dict(projector_deviation=float(np.abs(p1 - p2).max()),
                block_relative_deviation=dev / max(scale, 1e-300))


def principal_angles(p_a, p_b, m_minus):
    ua = np.linalg.svd(p_a)[0][:, :m_minus]
    ub = np.linalg.svd(p_b)[0][:, :m_minus]
    s = np.linalg.svd(ua.T @ ub, compute_uv=False)
    return [float(np.degrees(np.arccos(min(1.0, max(-1.0, v))))) for v in s]


# ------------------------------------------------------------------- main
def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((T1DIR / "cross_ratio_protocol.json").read_text())
    grid = np.array(protocol["grid"])
    blocks_x = protocol["contiguous_blocks"]
    assign = np.array([min(range(len(blocks_x)),
                           key=lambda b: 0 if blocks_x[b][0] <= x <= blocks_x[b][1] else 1)
                       for x in grid])
    block_of = np.searchsorted([b[1] for b in blocks_x], grid, side="left")
    block_of = np.clip(block_of, 0, len(blocks_x) - 1)
    idx_train = np.where(np.isin(block_of, TRAIN_BLOCKS))[0]
    idx_held = np.where(np.isin(block_of, HELDOUT_BLOCKS))[0]

    rows = {k: [] for k in ("hardy", "random", "direct", "o9", "o9geom",
                            "equation", "oracle", "cost", "angles", "dual")}
    summary, reference_info, verdicts = {}, {}, {}

    global N_REF
    for side_name in ("su2_3", "su3_2"):
        side = side_data(side_name)
        N_REF = N_REF_BY_SIDE[side_name]
        steps = STEPS_BY_SIDE[side_name]
        seeds = SEEDS_BY_SIDE[side_name]
        for (m_minus, m_plus) in RANKS_BY_SIDE[side_name]:
            tag = f"{side_name}_m{m_minus}+{m_plus}"
            t_setup = time.time()
            task, blk, sys_, maps = build_task(side, m_minus, m_plus)
            scale, checks = calibrate_primaries(task, blk)
            # the physical descendant quotient is fixed by the EXACT theory,
            # before training, so compression cannot invert exact null directions
            task.freeze_quotient({l: blk[l].module for l, _ in task.channels}, TAU)
            phi = {l: task.phi[l].numpy() for l, _ in task.channels}
            ref_coeffs, readout_bias = reference_coefficients(task, blk)
            ref = reference_curves(ref_coeffs, task.alphas, grid)
            setup_time = time.time() - t_setup
            # T1: reference error against the frozen KZ integration
            if side_name not in reference_info:
                r0, r1 = sys_["residue_0"], sys_["residue_1"]
                errs = []
                for label, _rep in task.channels:
                    a = float(task.alphas[label])
                    coeff = ref_coeffs[label]
                    v = [coeff[0]]
                    run = coeff[0].copy()
                    for n in range(1, 60):
                        v.append(np.linalg.solve(r0 - (a + n) * np.eye(2), r1 @ run))
                        run = run + v[-1]
                    exact = np.array([[x ** (a + n) for n in range(60)]
                                      for x in grid]) @ np.array(v)
                    trunc = ref[label]
                    errs.append([float(np.linalg.norm(trunc[i] - exact[i])
                                       / max(np.linalg.norm(exact[i]), 1e-300))
                                 for i in range(len(grid))])
                errs = np.array(errs)
                reference_info[side_name] = dict(
                    width=WIDTH_REF, L_ref=task.ref.dim, N_ref=N_REF,
                    primary_gram_check=checks, primary_scale=scale,
                    tau_readout=TAU_READOUT, readout_bias_vs_certified=readout_bias,
                    reference_error_max=float(errs.max()),
                    reference_error_on_train=float(errs[:, idx_train].max()),
                    reference_error_on_heldout=float(errs[:, idx_held].max()),
                    reference_error_per_block=[
                        float(errs[:, np.where(block_of == b)[0]].max())
                        for b in range(len(blocks_x))])

            q_hardy = torch.tensor(task.ref.hardy_isometry(m_minus, m_plus),
                                   dtype=CP.TORCH_DTYPE)
            tr_h, he_h, _ = evaluate(task, q_hardy, ref, grid, idx_train, idx_held)
            viol = affine_violation(task, q_hardy)
            gauge = gauge_null(task, q_hardy, ref, grid)
            rows["hardy"].append(dict(side=side_name, m_minus=m_minus, m_plus=m_plus,
                                      m=task.m, train_error=tr_h, heldout_error=he_h,
                                      **viol, **gauge))

            # ---- B random Grassmann baseline
            rnd = []
            for s in seeds:
                g = torch.Generator().manual_seed(1000 + s)
                y = torch.randn(task.ref.dim, task.m, generator=g, dtype=CP.TORCH_DTYPE)
                tr_r, he_r, _ = evaluate(task, CP.stiefel(y), ref, grid,
                                         idx_train, idx_held)
                rnd.append((tr_r, he_r))
                rows["random"].append(dict(side=side_name, m=task.m, seed=s,
                                           train_error=tr_r, heldout_error=he_r))
            # ---- C direct Grassmann (train-only)
            best_direct = None
            for s in seeds:
                model = DirectGrassmann(task.ref.dim, task.m,
                                        task.ref.hardy_isometry(m_minus, m_plus), s,
                                        noise=(0.0 if s == 0 else INIT_NOISE))
                res = train(task, model, ref, grid, idx_train, idx_held, steps, LR)
                rows["direct"].append(dict(side=side_name, m=task.m, seed=s,
                                           n_parameters=model.n_parameters,
                                           train_error=res["train_error"],
                                           heldout_error=res["heldout_error"],
                                           wall_time=res["wall_time"]))
                # model selection uses the TRAINING error only; the held-out
                # blocks never influence which seed is reported
                if best_direct is None or res["train_error"] < best_direct["train_error"]:
                    best_direct = res
            # ---- D O9 neural
            best_o9 = None
            for s in seeds:
                model = O9Network(task.ref.dim, task.m, HIDDEN, s,
                                  np.eye(task.ref.dim),
                                  init_scale=(0.0 if s == 0 else INIT_NOISE))
                model.q0 = torch.tensor(
                    np.linalg.qr(np.hstack([task.ref.hardy_isometry(m_minus, m_plus),
                                            np.eye(task.ref.dim)]))[0],
                    dtype=CP.TORCH_DTYPE)
                res = train(task, model, ref, grid, idx_train, idx_held, steps, LR)
                rows["o9"].append(dict(side=side_name, m=task.m, seed=s,
                                       hidden=HIDDEN, n_parameters=model.n_parameters,
                                       train_error=res["train_error"],
                                       heldout_error=res["heldout_error"],
                                       wall_time=res["wall_time"]))
                if best_o9 is None or res["train_error"] < best_o9["train_error"]:
                    best_o9 = res
            # ---- E geometry-assisted O9: fit the O9 output to the direct optimum
            geo = None
            q_dir = best_direct["q"]
            model = O9Network(task.ref.dim, task.m, HIDDEN, 0, np.eye(task.ref.dim),
                              init_scale=INIT_NOISE)
            model.q0 = torch.tensor(
                np.linalg.qr(np.hstack([task.ref.hardy_isometry(m_minus, m_plus),
                                        np.eye(task.ref.dim)]))[0], dtype=CP.TORCH_DTYPE)
            opt = torch.optim.Adam(model.parameters(), lr=LR)
            for _ in range(200):
                opt.zero_grad()
                lo = ((model() - q_dir) ** 2).sum()
                lo.backward()
                opt.step()
            res = train(task, model, ref, grid, idx_train, idx_held, steps, LR)
            geo = res
            rows["o9geom"].append(dict(side=side_name, m=task.m,
                                       lift_residual=float(
                                           torch.norm(model() - q_dir).detach()),
                                       train_error=res["train_error"],
                                       heldout_error=res["heldout_error"],
                                       wall_time=res["wall_time"]))
            # ---- G oracles
            best_oracle = None
            all_idx = np.arange(len(grid))
            for s in seeds:
                model = DirectGrassmann(task.ref.dim, task.m,
                                        task.ref.hardy_isometry(m_minus, m_plus), s,
                                        noise=(0.0 if s == 0 else INIT_NOISE))
                res = train(task, model, ref, grid, all_idx, idx_held, steps, LR)
                if best_oracle is None or res["train_error"] < best_oracle["train_error"]:
                    best_oracle = res   # the oracle fits the full domain by design
            _tr_o, he_o, _ = evaluate(task, best_oracle["q"], ref, grid,
                                      idx_train, idx_held)
            rows["oracle"].append(dict(side=side_name, m=task.m,
                                       kind="GLOBAL_ORACLE",
                                       fitted_on="all 5 cross-ratio blocks",
                                       fit_error=best_oracle["train_error"],
                                       heldout_error=he_o))
            rows["oracle"].append(dict(side=side_name, m=task.m,
                                       kind="TRAIN_ONLY_GRASSMANN",
                                       fitted_on="training blocks only",
                                       fit_error=best_direct["train_error"],
                                       heldout_error=best_direct["heldout_error"]))
            # ---- T8 trainability statistic
            def eta(trained):
                denom = he_h - he_o
                return float((he_h - trained) / denom) if denom > 0 else None
            # ---- T9 subspace recovery
            def proj(q):
                qq = q[:, :m_minus].detach().numpy()
                return qq @ qq.T
            p_or, p_dir, p_o9 = proj(best_oracle["q"]), proj(q_dir), proj(best_o9["q"])
            rows["angles"].append(dict(
                side=side_name, m=task.m,
                direct_vs_oracle_frobenius=float(np.linalg.norm(p_dir - p_or)),
                o9_vs_oracle_frobenius=float(np.linalg.norm(p_o9 - p_or)),
                direct_vs_o9_frobenius=float(np.linalg.norm(p_dir - p_o9)),
                hardy_vs_oracle_frobenius=float(np.linalg.norm(
                    proj(q_hardy) - p_or)),
                direct_vs_oracle_angles=principal_angles(p_dir, p_or, m_minus),
                o9_vs_oracle_angles=principal_angles(p_o9, p_or, m_minus)))
            summary[tag] = dict(
                side=side_name, m=task.m, m_minus=m_minus, m_plus=m_plus,
                n_descendants=task.n_max,
                hardy_train=tr_h, hardy_heldout=he_h,
                random_heldout_best=float(min(r[1] for r in rnd)),
                direct_train=best_direct["train_error"],
                direct_heldout=best_direct["heldout_error"],
                o9_train=best_o9["train_error"], o9_heldout=best_o9["heldout_error"],
                o9_geometry_heldout=geo["heldout_error"],
                oracle_full_domain=best_oracle["train_error"],
                oracle_heldout=he_o,
                eta_direct=eta(best_direct["heldout_error"]),
                eta_o9=eta(best_o9["heldout_error"]),
                eta_o9_geometry=eta(geo["heldout_error"]),
                setup_seconds=setup_time,
                fock_states=task.pattern.n_states,
                direct_parameters=task.ref.dim * task.m,
                o9_parameters=O9Network(task.ref.dim, task.m, HIDDEN, 0,
                                        np.eye(task.ref.dim)).n_parameters,
                o9_hidden=HIDDEN,
                grassmann_tangent_rank=m_minus * (task.ref.dim - m_minus))
            rows["cost"].append(dict(
                side=side_name, m=task.m, L_ref=task.ref.dim, N=N_REF,
                fock_basis_states=task.pattern.n_states,
                fock_nonzeros=int(len(task.pattern.rows)),
                direct_parameters=task.ref.dim * task.m,
                o9_parameters=summary[tag]["o9_parameters"],
                accessible_tangent_rank=summary[tag]["grassmann_tangent_rank"],
                setup_seconds=setup_time,
                query_seconds=None, optimiser_seconds=None))
            print(f"[{tag}] hardy {he_h:.4f}  direct {best_direct['heldout_error']:.4f} "
                  f" o9 {best_o9['heldout_error']:.4f}  oracle {he_o:.4f}", flush=True)
            wjson(OUT / "training_summary.json", summary)
            wjson(OUT / "reference_theory.json", reference_info)
            for key, name in (("hardy", "hardy_baseline"),
                              ("random", "random_grassmann"),
                              ("direct", "direct_grassmann"), ("o9", "o9_training"),
                              ("o9geom", "o9_geometry_assisted"),
                              ("oracle", "oracle_bounds"),
                              ("angles", "subspace_angles"),
                              ("cost", "cost_accounting")):
                if rows[key]:
                    wcsv(OUT / f"{name}.csv", rows[key])

    # ---------------- T11 dual-side comparison through the frozen transport
    dual = []
    su2_keys = [k for k in summary if summary[k]["side"] == "su2_3"]
    su3_keys = [k for k in summary if summary[k]["side"] == "su3_2"]
    for ka in su2_keys:
        for kb in su3_keys:
            a, b = summary[ka], summary[kb]
            dual.append(dict(
                su2_config=ka, su3_config=kb,
                su2_heldout=a["direct_heldout"], su3_heldout=b["direct_heldout"],
                heldout_ratio=a["direct_heldout"] / max(b["direct_heldout"], 1e-300),
                su2_eta=a["eta_direct"], su3_eta=b["eta_direct"],
                su2_hardy=a["hardy_heldout"], su3_hardy=b["hardy_heldout"],
                su2_setup_seconds=a["setup_seconds"], su3_setup_seconds=b["setup_seconds"],
                su2_fock_states=a["fock_states"], su3_fock_states=b["fock_states"],
                landscapes_comparable=bool(
                    abs(np.log10(max(a["direct_heldout"], 1e-300))
                        - np.log10(max(b["direct_heldout"], 1e-300))) < 0.5)))
    rows["dual"] = dual

    # ---------------- T13 verdicts
    def improved(key_t, key_h):
        return [summary[k] for k in summary
                if summary[k][key_t] < 0.9 * summary[k][key_h]]
    direct_learns = improved("direct_heldout", "hardy_heldout")
    o9_learns = improved("o9_heldout", "hardy_heldout")
    geo_learns = improved("o9_geometry_heldout", "hardy_heldout")
    o9_beats_direct = [k for k in summary
                       if summary[k]["o9_heldout"] < 0.9 * summary[k]["direct_heldout"]]
    verdicts = dict(
        charged_direct_grassmann=("CHARGED_DIRECT_GRASSMANN_LEARNS" if direct_learns
                                  else "CHARGED_DIRECT_GRASSMANN_FAILS"),
        charged_o9_parameter_training=("CHARGED_O9_PARAMETER_TRAINING_LEARNS"
                                       if o9_learns
                                       else "CHARGED_O9_PARAMETER_TRAINING_FAILS"),
        charged_o9_geometry_assisted=("CHARGED_O9_GEOMETRY_ASSISTED_LEARNS"
                                      if geo_learns else "NOT_DEMONSTRATED"),
        neural_value=("NEURAL_PARAMETERIZATION_ADDS_VALUE" if o9_beats_direct
                      else "ADAPTIVE_SUBSPACE_ONLY_NO_NEURAL_ADVANTAGE"),
        dual_training=("DUAL_TRAINING_EQUIVALENT"
                       if dual and all(d["landscapes_comparable"] for d in dual)
                       else "DUAL_TRAINING_DIFFERENT"),
        cost=("COST_ADVANTAGE_NOT_ESTABLISHED"),
        equation_informed_arm="NOT_RUN")
    wjson(OUT / "charged_training_verdicts.json", dict(
        verdicts=verdicts,
        preregistered=dict(width_ref=WIDTH_REF, n_ref=N_REF_BY_SIDE,
                           ranks=RANKS_BY_SIDE, tau=TAU,
                           steps_by_side=STEPS_BY_SIDE, seeds_by_side=SEEDS_BY_SIDE,
                           steps=STEPS, oracle_steps=ORACLE_STEPS, lr=LR,
                           seeds=SEEDS, oracle_seeds=ORACLE_SEEDS, hidden=HIDDEN,
                           train_blocks=TRAIN_BLOCKS, heldout_blocks=HELDOUT_BLOCKS,
                           real_grassmannian=REAL_GRASSMANNIAN,
                           n_ref_by_side=N_REF_BY_SIDE, ranks_by_side=RANKS_BY_SIDE,
                           tau_readout=TAU_READOUT, init_noise=INIT_NOISE,
                           improvement_criterion="held-out error below 0.9 x Hardy"),
        note=("eta_learn is reported per configuration in training_summary.json; "
              "no success threshold was set after seeing results")))
    wjson(OUT / "channel_metric.json", dict(
        metric="identity in the frozen Test One singlet basis",
        source=("the singlet basis is orthonormal in the orthonormal external "
                "product basis, so the induced Hermitian channel metric is the "
                "identity; it is fixed before training and never whitened "
                "against the target data"),
        whitened_with_targets=False))
    wjson(OUT / "reference_theory.json", reference_info)
    wjson(OUT / "training_summary.json", summary)
    for key, name in (("hardy", "hardy_baseline"), ("random", "random_grassmann"),
                      ("direct", "direct_grassmann"), ("o9", "o9_training"),
                      ("o9geom", "o9_geometry_assisted"), ("oracle", "oracle_bounds"),
                      ("angles", "subspace_angles"), ("cost", "cost_accounting"),
                      ("dual", "dual_training")):
        wcsv(OUT / f"{name}.csv", rows[key])
    wjson(OUT / "split_manifest.json", dict(
        source="frozen Phase 2 Test One cross_ratio_protocol.json",
        contiguous_blocks=blocks_x, train_blocks=TRAIN_BLOCKS,
        heldout_blocks=HELDOUT_BLOCKS,
        n_train_nodes=int(len(idx_train)), n_heldout_nodes=int(len(idx_held)),
        random_split_used=False,
        fixed_before_any_training=True))
    print("wall time %.1fs" % (time.time() - t_start))
    return summary


if __name__ == "__main__":
    main()
