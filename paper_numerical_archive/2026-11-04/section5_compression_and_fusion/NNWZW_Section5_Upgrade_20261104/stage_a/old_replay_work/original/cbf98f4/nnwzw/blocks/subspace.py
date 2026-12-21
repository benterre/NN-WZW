"""O8/O9: is the neural feature subspace genuinely trainable, or gauge only?

A finite one-particle feature architecture is physically non-trivial only if the
rank-``m`` PROJECTOR ``P_theta`` onto the feature subspace moves with the
parameters.  An internal basis rotation ``U_theta : H_m -> H_m`` leaves
``P_theta = P_0`` and is gauge-equivalent: it changes no physical prediction.
"""
from __future__ import annotations

import numpy as np

TOL = 1e-12


def projector_from_basis(cols: np.ndarray) -> np.ndarray:
    q, _r = np.linalg.qr(cols)
    return q @ q.conj().T


def internal_rotation_projector(ambient: int, rank: int, seed: int) -> np.ndarray:
    """The R3 'learned isometry': a unitary acting INSIDE the fixed m-dim span."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(rank, rank)) + 1j * rng.normal(size=(rank, rank))
    q, r = np.linalg.qr(a)
    u = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
    base = np.zeros((ambient, rank), dtype=complex)
    base[:rank, :rank] = np.eye(rank)
    return projector_from_basis(base @ u.conj().T), u


def grassmann_projector(bmat: np.ndarray, ambient: int, rank: int) -> np.ndarray:
    """``A = [[0, -B^dag],[B, 0]]``, ``U = exp(A)``, ``P = U P_0 U^dag``.

    Hermitian, idempotent and rank-preserving for every parameter value, so CAR
    stays exact; and it genuinely moves the subspace.
    """
    from scipy.linalg import expm
    a = np.zeros((ambient, ambient), dtype=complex)
    a[rank:, :rank] = bmat
    a[:rank, rank:] = -bmat.conj().T
    u = expm(a)
    p0 = np.zeros((ambient, ambient), dtype=complex)
    p0[:rank, :rank] = np.eye(rank)
    return u @ p0 @ u.conj().T


class FeatureNetwork:
    """A declared trainable network whose OUTPUT generates the subspace.

    A small real MLP maps a fixed latent input to the entries of ``B_theta``; the
    subspace is then produced by the Grassmannian exponential above.  The network
    is what carries the parameters -- an arbitrary free matrix would not count.
    """

    def __init__(self, ambient: int, rank: int, hidden: int, seed: int):
        self.L, self.m, self.hidden = ambient, rank, hidden
        rng = np.random.default_rng(seed)
        n_out = 2 * (ambient - rank) * rank
        self.n_in = 8
        self.w1 = rng.normal(size=(self.n_in, hidden)) / np.sqrt(self.n_in)
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(size=(hidden, n_out)) / np.sqrt(hidden)
        self.b2 = np.zeros(n_out)
        self.x_in = rng.normal(size=self.n_in)

    @property
    def n_parameters(self) -> int:
        return self.w1.size + self.b1.size + self.w2.size + self.b2.size

    def get_flat(self) -> np.ndarray:
        return np.concatenate([self.w1.ravel(), self.b1, self.w2.ravel(), self.b2])

    def set_flat(self, v: np.ndarray) -> None:
        i = 0
        for arr in (self.w1, self.b1, self.w2, self.b2):
            n = arr.size
            arr[...] = v[i:i + n].reshape(arr.shape)
            i += n

    def b_matrix(self) -> np.ndarray:
        h = np.tanh(self.x_in @ self.w1 + self.b1)
        out = h @ self.w2 + self.b2
        half = out.size // 2
        return (out[:half] + 1j * out[half:]).reshape(self.L - self.m, self.m)

    def projector(self) -> np.ndarray:
        return grassmann_projector(self.b_matrix(), self.L, self.m)


def projector_tangent(net: "FeatureNetwork", eps: float = 1e-6) -> dict:
    """``d P / d theta_mu`` by central differences; Frobenius norms and tangent rank."""
    base = net.get_flat().copy()
    p0 = net.projector()
    tangents = []
    for mu in range(len(base)):
        v = base.copy()
        v[mu] += eps
        net.set_flat(v)
        pp = net.projector()
        v[mu] -= 2 * eps
        net.set_flat(v)
        pm = net.projector()
        tangents.append(((pp - pm) / (2 * eps)).ravel())
    net.set_flat(base)
    t = np.array(tangents)
    norms = np.linalg.norm(t, axis=1)
    mat = np.concatenate([t.real, t.imag], axis=1)
    sv = np.linalg.svd(mat, compute_uv=False)
    scale = max(1.0, float(sv.max())) if len(sv) else 1.0
    return dict(
        n_parameters=len(base),
        max_dP_dtheta_frobenius=float(norms.max()),
        mean_dP_dtheta_frobenius=float(norms.mean()),
        moves_subspace=bool(norms.max() > 1e-8),
        grassmannian_dimension=2 * net.m * (net.L - net.m),
        accessible_tangent_rank=int(np.sum(sv > 1e-7 * scale)),
        projector_hermitian=bool(np.max(np.abs(p0 - p0.conj().T)) < 1e-10),
        projector_idempotent=bool(np.max(np.abs(p0 @ p0 - p0)) < 1e-10),
        projector_rank=int(round(float(np.trace(p0).real))))


def audit_internal_rotation(ambient: int, rank: int, seeds=(0, 1, 2, 3)) -> dict:
    """O8: does the existing 'learned isometry' move the projector at all?"""
    base = np.zeros((ambient, rank), dtype=complex)
    base[:rank, :rank] = np.eye(rank)
    p0 = projector_from_basis(base)
    devs, unitary_devs = [], []
    for s in seeds:
        p, u = internal_rotation_projector(ambient, rank, s)
        devs.append(float(np.max(np.abs(p - p0))))
        unitary_devs.append(float(np.max(np.abs(u.conj().T @ u - np.eye(rank)))))
    return dict(
        ambient=ambient, rank=rank,
        max_projector_deviation=float(max(devs)),
        max_unitarity_deviation=float(max(unitary_devs)),
        projector_is_invariant=bool(max(devs) < 1e-10),
        verdict=("EXISTING_NEURAL_LIFT_GAUGE_ONLY" if max(devs) < 1e-10
                 else "EXISTING_NEURAL_LIFT_MOVES_SUBSPACE"))
