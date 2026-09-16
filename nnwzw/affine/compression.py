"""Part T: finite-resource CAR compression of the affine-sewn block.

Reference theory
----------------
One-particle space ``H_Lref = C^6 (x) C^{2W}`` (six flavours, ``2W`` half-integer
NS modes ``n = -W+1/2 ... W-1/2``), Dirac sea ``n < 0``.  Current symbols are the
certified fermion bilinears ``A^g_p = t^g (x) Shift(p)``.

Compression
-----------
``Q_theta : C^m -> H_Lref`` an isometry, split as ``Q = [Q_- | Q_+]`` with the
first ``m_-`` columns declaring the compressed sea, so
``P_theta = Q_- Q_-^dagger`` is exactly the learned one-particle projector of the
O9 family.  Second quantisation ``Gamma(Q_theta)`` acts on symbols by
``Ahat = Q^dagger A Q`` and on states by ``psi^dagger_v -> psi^dagger_{Q^dagger v}``.
CAR is exact in the compressed Fock space ``Lambda^*(C^m)`` because ``Q`` is an
isometry; the affine relations are *not* preserved and are measured, not assumed.

Declared before training
------------------------
The compressed block keeps the exact channel prefactor ``x^{alpha_lambda}``,
which is fixed by the declared external and channel labels (representation
theory), and compresses only the descendant series -- i.e. the Gram matrices.
This scoping is fixed in the protocol before any training run so that the
trainability statistic measures subspace learning rather than one scalar
exponent.  The affine relations that compression *does* break are measured, not
assumed: the structure-constant residual and the Schwinger-term residual of the
compressed symbols are recorded for every rank in ``hardy_baseline.csv``.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

TORCH_DTYPE = torch.float64


# --------------------------------------------------------------- reference
class Reference:
    """One-particle data of the reference finite CAR theory."""

    def __init__(self, width: int, alg_n: int):
        self.width = width
        self.alg_n = alg_n
        self.n_modes = 2 * width
        self.dim = 6 * self.n_modes
        self.modes = np.arange(self.n_modes) - width + 0.5
        self.energy = np.diag(np.kron(self.modes, np.ones(6)))
        self.sea_mask = np.kron(self.modes < 0, np.ones(6, bool))

    def index(self, flavour: int, mode_i: int) -> int:
        return mode_i * 6 + flavour

    def shift(self, p: int) -> np.ndarray:
        out = np.zeros((self.n_modes, self.n_modes))
        for j in range(self.n_modes):
            t = j - p
            if 0 <= t < self.n_modes:
                out[t, j] = 1.0
        return out

    def flavour_matrix(self, gmat: np.ndarray) -> np.ndarray:
        """``t (x) I_3`` for su(2) or ``I_2 (x) t`` for su(3) on ``C^6``."""
        g = np.asarray(gmat, dtype=float)
        return np.kron(g, np.eye(3)) if self.alg_n == 2 else np.kron(np.eye(2), g)

    def symbol(self, gmat: np.ndarray, p: int) -> np.ndarray:
        return np.kron(self.shift(p), self.flavour_matrix(gmat))

    def hardy_isometry(self, m_minus: int, m_plus: int) -> np.ndarray:
        """Canonical truncation: lowest-|n| filled modes, then lowest empty ones."""
        filled = [i for i in range(self.dim) if self.sea_mask[i]]
        empty = [i for i in range(self.dim) if not self.sea_mask[i]]
        filled.sort(key=lambda i: -self.modes[i // 6])     # closest to the surface
        empty.sort(key=lambda i: self.modes[i // 6])
        cols = filled[:m_minus] + empty[:m_plus]
        q = np.zeros((self.dim, len(cols)))
        for c, i in enumerate(cols):
            q[i, c] = 1.0
        return q


# --------------------------------------------------------------- Fock window
def reachable_states(m: int, m_minus: int, seeds, allowed, depth: int):
    """States reachable from ``seeds`` by ``depth`` hops through ``allowed`` pairs.

    ``allowed`` is the set of one-particle transitions ``(alpha, beta)`` that the
    compressed current symbols can actually make, so the basis stays as small as
    the operators allow without any approximation.
    """
    have = set(seeds)
    frontier = set(seeds)
    for _ in range(depth):
        new = set()
        for st in frontier:
            for (a, b) in allowed:
                if b not in st:
                    continue
                if a != b and a in st:
                    continue
                cand = frozenset((st - {b}) | {a})
                if cand not in have:
                    new.add(cand)
        have |= new
        frontier = new
    return sorted(have, key=lambda s: tuple(sorted(s)))


class FockPattern:
    """Particle-hole basis of ``Lambda^{m_-}(C^m)`` truncated at an excitation level."""

    def __init__(self, m: int, m_minus: int, max_excitation: int, charge: int = 0,
                 states=None):
        self.m, self.m_minus, self.charge = m, m_minus, charge
        self.max_excitation = max_excitation
        occ0 = frozenset(range(m_minus))
        if states is None:
            states = []
            for h in range(max_excitation + 1):
                for holes in itertools.combinations(range(m_minus), h):
                    for parts in itertools.combinations(range(m_minus, m), h + charge):
                        states.append(frozenset((occ0 - set(holes)) | set(parts)))
        states = list(states)
        self.states = states
        self.index = {s: i for i, s in enumerate(states)}
        self.vacuum = self.index.get(occ0, 0)
        rows, cols, al, be, sg = [], [], [], [], []
        for j, s in enumerate(states):
            srt = sorted(s)
            for beta in srt:
                for alpha in range(m):
                    if alpha != beta and alpha in s:
                        continue
                    new = (s - {beta}) | {alpha}
                    i = self.index.get(frozenset(new))
                    if i is None:
                        continue
                    if alpha == beta:
                        sign = 1.0
                    else:
                        s1 = sum(1 for b in s if b < beta)
                        rest = s - {beta}
                        s2 = sum(1 for b in rest if b < alpha)
                        sign = float((-1) ** (s1 + s2))
                    rows.append(i)
                    cols.append(j)
                    al.append(alpha)
                    be.append(beta)
                    sg.append(sign)
        self.rows = torch.tensor(rows, dtype=torch.long)
        self.cols = torch.tensor(cols, dtype=torch.long)
        self.alpha = torch.tensor(al, dtype=torch.long)
        self.beta = torch.tensor(be, dtype=torch.long)
        self.sign = torch.tensor(sg, dtype=TORCH_DTYPE)
        self.n_states = len(states)
        occ_mat = torch.zeros(self.n_states, m, dtype=TORCH_DTYPE)
        for i, s in enumerate(states):
            for a in s:
                occ_mat[i, a] = 1.0
        self.occupancy = occ_mat

    def batch_values(self, amat: torch.Tensor):
        """Per-transition amplitudes and the normal-ordering shift for ``:Q_A:``."""
        return (self.sign * amat[self.alpha, self.beta],
                -torch.einsum("aa->", amat[:self.m_minus, :self.m_minus]))

    def apply_batch(self, prepared, src: torch.Tensor) -> torch.Tensor:
        """``:Q_A:`` applied to every column of ``src`` at once."""
        aval, shift = prepared
        vals = aval.unsqueeze(1) * src[self.cols, :]
        out = torch.zeros_like(src).index_add(0, self.rows, vals)
        return out + shift * src

    def operator(self, amat: torch.Tensor) -> torch.Tensor:
        """``:Q_A:`` as a sparse matrix on the truncated particle-hole basis."""
        vals = self.sign * amat[self.alpha, self.beta]
        idx = torch.stack([self.rows, self.cols])
        diag = torch.arange(self.n_states, dtype=torch.long)
        shift = -torch.einsum("aa->", amat[:self.m_minus, :self.m_minus])
        idx = torch.cat([idx, torch.stack([diag, diag])], dim=1)
        vals = torch.cat([vals, shift.expand(self.n_states)])
        return torch.sparse_coo_tensor(idx, vals,
                                       (self.n_states, self.n_states)).coalesce()

    def apply_bilinear(self, amat: torch.Tensor, vec: torch.Tensor,
                       normal_order: bool = True) -> torch.Tensor:
        """``:Q_A: v`` with ``:Q_A: = sum c^dag_a A_ab c_b - tr(A P)``."""
        vals = self.sign * amat[self.alpha, self.beta] * vec[self.cols]
        out = torch.zeros_like(vec)
        out = out.index_add(0, self.rows, vals)
        if normal_order:
            out = out - torch.einsum("aa->", amat[:self.m_minus, :self.m_minus]) * vec
        return out


# --------------------------------------------------------------- compressed block
def compressed_symbols(ref: Reference, qmat: torch.Tensor, gmats, modes) -> dict:
    """``Ahat^g_p = Q^dagger A^g_p Q`` for every generator and mode needed."""
    out = {}
    for g, gm in enumerate(gmats):
        for p in modes:
            a = torch.tensor(ref.symbol(gm, p), dtype=TORCH_DTYPE)
            out[(g, p)] = qmat.T @ a @ qmat
    return out


def primary_states(pattern: FockPattern, qmat: torch.Tensor, ref: Reference,
                   pairs) -> list[torch.Tensor]:
    """Charge-2 primary multiplet components, compressed by ``Gamma(Q)``.

    ``pairs[v]`` is a list of ``(flavour_a, flavour_b, coefficient)`` describing
    ``sum_c psi^dagger_{a,1/2} psi^dagger_{b,1/2}`` for multiplet component ``v``.
    """
    mode_i = ref.width          # the first empty mode, n = +1/2
    out = []
    for terms in pairs:
        vec = torch.zeros(pattern.n_states, dtype=TORCH_DTYPE)
        for (fa, fb, coeff) in terms:
            ua = qmat[ref.index(fa, mode_i), :]
            ub = qmat[ref.index(fb, mode_i), :]
            for a in range(pattern.m):
                if ua[a] == 0:
                    continue
                for b in range(pattern.m):
                    if ub[b] == 0 or a == b:
                        continue
                    base = frozenset(range(pattern.m_minus))
                    if a in base or b in base:
                        continue
                    new = frozenset(base | {a, b})
                    idx = pattern.index.get(new)
                    if idx is None:
                        continue
                    s1 = sum(1 for x in base if x < b)
                    s2 = sum(1 for x in (base | {b}) if x < a)
                    sign = float((-1) ** (s1 + s2))
                    vec = vec.index_add(
                        0, torch.tensor([idx]),
                        (coeff * sign * ua[a] * ub[b]).reshape(1))
        out.append(vec)
    return out


def module_states(pattern: FockPattern, operators: dict, basis, primaries,
                  cache: dict | None = None):
    """``X^{g_1}_{-m_1} ... |lambda, v>`` for every PBW word in ``basis``.

    Words sharing a leading mode are applied in one sparse matrix product, so a
    whole grade costs a handful of ``spmm`` calls rather than one per word.
    """
    cache = {} if cache is None else cache
    todo = [(mon, v) for mon, v in basis if (mon, v) not in cache]
    pending = list(todo)
    while pending:
        need = []
        for mon, v in pending:
            if not mon:
                cache[(mon, v)] = primaries[v]
            elif (mon[1:], v) not in cache:
                need.append((mon[1:], v))
        if need:
            pending = need
            continue
        groups: dict = {}
        for mon, v in pending:
            if mon:
                groups.setdefault(mon[0], []).append((mon, v))
        for (m1, g1), items in groups.items():
            src = torch.stack([cache[(mon[1:], v)] for mon, v in items], dim=1)
            res = pattern.apply_batch(operators[(g1, -m1)], src)
            for col, (mon, v) in enumerate(items):
                cache[(mon, v)] = res[:, col]
        break
    for mon, v in basis:
        if (mon, v) not in cache:
            m1, g1 = mon[0]
            cache[(mon, v)] = pattern.apply_batch(
                operators[(g1, -m1)], cache[(mon[1:], v)].unsqueeze(1))[:, 0]
    return torch.stack([cache[(mon, v)] for mon, v in basis])


def compressed_gram(states: torch.Tensor) -> torch.Tensor:
    return states @ states.T


def pseudo_inverse(gram: torch.Tensor, threshold: float) -> torch.Tensor:
    w, u = torch.linalg.eigh(gram)
    scale = torch.clamp(w.abs().max(), min=1.0)
    keep = w > threshold * scale
    wi = torch.where(keep, 1.0 / torch.clamp(w, min=1e-300), torch.zeros_like(w))
    return (u * wi) @ u.T


def block_coefficients(grams, ccov, dcov, threshold: float) -> torch.Tensor:
    """``T_n = D_n Ghat_n^+ C_n`` for each grade, as a stacked tensor."""
    out = []
    for n, g in enumerate(grams):
        gp = pseudo_inverse(g, threshold)
        c = ccov[n]
        d = dcov[n]
        out.append(torch.einsum("ip,ij,jq->pq", d, gp, c))
    return out


def tikhonov_pinv_apply(gram: torch.Tensor, rhs: torch.Tensor,
                        tau: float) -> torch.Tensor:
    """``G^+ rhs`` as ``G (G^2 + eps^2)^{-1} rhs`` with ``eps = tau max_I G_II``.

    A smooth surrogate for the frozen hard rank cut: eigenvalues far above
    ``eps`` invert normally and those far below are suppressed, with no
    eigendecomposition (whose gradient is singular on the degenerate null space)
    and no division by a vanishing diagonal.  The scale is the largest diagonal
    entry, which is smooth and strictly positive, so the whole readout is
    Lipschitz in ``theta`` -- essential, because the *exact* Hardy truncation sits
    on the boundary where several descendant words become null.
    """
    n = gram.shape[0]
    scale = torch.clamp(torch.diagonal(gram).abs().max(), min=1e-30)
    eps = tau * scale
    sol = torch.linalg.solve(gram @ gram + (eps ** 2) * torch.eye(
        n, dtype=gram.dtype), rhs)
    return gram @ sol


class CompressedTask:
    """Everything theta-independent for one side of the charged block."""

    def __init__(self, alg, level, ext_reps, channels, width, n_max,
                 m_minus, m_plus, primary_pairs, phi, alphas, tau):
        from .module import AffineModule
        self.alg, self.level, self.n_max, self.tau = alg, level, n_max, tau
        self.ref = Reference(width, alg.n)
        self.m_minus, self.m_plus = m_minus, m_plus
        self.m = m_minus + m_plus
        self.gmats = [np.array([[float(v) for v in r] for r in mm]) for mm in alg.mats]
        self.symbol_np = {(g, -p): self.ref.symbol(self.gmats[g], -p)
                          for g in range(alg.dim) for p in range(1, n_max + 1)}
        self.pattern = FockPattern(self.m, m_minus, n_max, charge=2)
        self.channels = channels
        self.modules = {lab: AffineModule(alg, rep, level, n_max)
                        for lab, rep in channels}
        self.primary_pairs = primary_pairs
        self.phi = {lab: torch.tensor(phi[lab], dtype=TORCH_DTYPE) for lab, _ in channels}
        self.alphas = alphas
        self.ccov, self.dcov = {}, {}
        self.quotient, self.cred, self.dred = {}, {}, {}
        self._pair_index = self._build_pair_index()
        self._primary_scale = None
        self._primary_trace = None

    def freeze_quotient(self, ref_modules, threshold):
        """Attach the (theta-independent) Ward coupling covectors, grade by grade.

        ``C_n`` and ``D_n`` come from the affine Ward identity and the finite
        representation data alone, so they are fixed once from the exact
        reference modules and never re-derived during training.  ``threshold``
        is accepted for signature compatibility with the reference rank cut; the
        compressed readout uses ``tikhonov_pinv_apply`` instead.
        """
        for label, _rep in self.channels:
            mod = ref_modules[label]
            us, cs, ds = [], [], []
            for n in range(self.n_max + 1):
                scl = mod.gram_scaling(n)
                g = mod.normalised_gram(n)
                w, v = np.linalg.eigh(g)
                keep = w > threshold * max(1.0, float(np.abs(w).max()))
                u = (v[:, keep].T / scl).T          # back to raw PBW coordinates
                u = u / np.linalg.norm(u, axis=0, keepdims=True)
                us.append(torch.tensor(u, dtype=TORCH_DTYPE))
                cn = np.real(self.ccov[label][n]).reshape(len(scl), -1)
                dn = np.real(self.dcov[label][n]).reshape(len(scl), -1)
                cs.append(torch.tensor(cn, dtype=TORCH_DTYPE))
                ds.append(torch.tensor(dn, dtype=TORCH_DTYPE))
            self.quotient[label], self.cred[label], self.dred[label] = us, cs, ds

    # -- primary construction ------------------------------------------------
    def _build_pair_index(self):
        base = frozenset(range(self.m_minus))
        rows, aa, bb, ss = [], [], [], []
        for a in range(self.m):
            if a in base:
                continue
            for b in range(self.m):
                if b in base or b == a:
                    continue
                idx = self.pattern.index.get(frozenset(base | {a, b}))
                if idx is None:
                    continue
                s1 = sum(1 for x in base if x < b)
                s2 = sum(1 for x in (base | {b}) if x < a)
                rows.append(idx)
                aa.append(a)
                bb.append(b)
                ss.append(float((-1) ** (s1 + s2)))
        return (torch.tensor(rows, dtype=torch.long), torch.tensor(aa, dtype=torch.long),
                torch.tensor(bb, dtype=torch.long), torch.tensor(ss, dtype=TORCH_DTYPE))

    def primaries(self, qmat: torch.Tensor, label: str):
        rows, aa, bb, ss = self._pair_index
        mode_i = self.ref.width
        out = []
        for terms in self.primary_pairs[label]:
            vec = torch.zeros(self.pattern.n_states, dtype=TORCH_DTYPE)
            for (fa, fb, coeff) in terms:
                ua = qmat[self.ref.index(fa, mode_i), :]
                ub = qmat[self.ref.index(fb, mode_i), :]
                vec = vec.index_add(0, rows, coeff * ss * ua[aa] * ub[bb])
            out.append(vec)
        return out

    # -- forward -------------------------------------------------------------
    def symbols(self, qmat: torch.Tensor):
        return {key: qmat.T @ torch.tensor(a, dtype=TORCH_DTYPE) @ qmat
                for key, a in self.symbol_np.items()}

    def coefficients(self, qmat: torch.Tensor) -> dict:
        syms = self.symbols(qmat)
        ops = {k: self.pattern.batch_values(v) for k, v in syms.items()}
        out = {}
        for label, rep in self.channels:
            mod = self.modules[label]
            prim = self.primaries(qmat, label)
            # three-point normalisation convention: the compressed primary carries
            # the same total norm as the exact one, exactly as <lambda|lambda> is
            # fixed by the representation in the uncompressed theory
            if self._primary_trace is not None:
                tr = sum((p * p).sum() for p in prim)
                prim = [p * torch.sqrt(self._primary_trace[label]
                                       / torch.clamp(tr, min=1e-30)) for p in prim]
            elif self._primary_scale is not None:
                prim = [p * self._primary_scale[label] for p in prim]
            coeffs = []
            cache: dict = {}
            for n in range(self.n_max + 1):
                states = module_states(self.pattern, ops, mod.basis[n], prim, cache)
                gram = states @ states.T
                gn = gram
                c = self.cred[label][n]
                dv = self.dred[label][n]
                y = tikhonov_pinv_apply(gn, c, self.tau)
                tens = dv.T @ y
                coeffs.append(self.phi[label] @ tens.reshape(-1))
            out[label] = torch.stack(coeffs)
        return out

    def block(self, coeffs: dict, xs: np.ndarray) -> dict:
        out = {}
        for label, cf in coeffs.items():
            alpha = float(self.alphas[label])
            powers = torch.tensor(
                np.array([[x ** (alpha + n) for n in range(self.n_max + 1)] for x in xs]),
                dtype=TORCH_DTYPE)
            out[label] = powers @ cf
        return out


def stiefel(ymat: torch.Tensor) -> torch.Tensor:
    """Retraction onto the Stiefel manifold by sign-fixed QR.

    QR is used rather than ``(Y^T Y)^{-1/2}`` because the natural starting point
    (the canonical Hardy truncation) is already orthonormal, where the symmetric
    square root has a degenerate eigendecomposition.
    """
    q, r = torch.linalg.qr(ymat)
    return q * torch.sign(torch.diagonal(r)).unsqueeze(0)
