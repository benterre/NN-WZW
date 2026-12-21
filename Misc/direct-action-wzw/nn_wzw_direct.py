"""Direct matrix-valued neural fields with a finite WZW action regulator.

No Wakimoto fields, affine central-charge formulas, or precomputed conformal
blocks enter this module. Full-width compact networks use a pullback of node
Haar measure. Finite-element interpolation and the radial WZ extension remain
regulators whose continuum limit must be tested, not assumed.

The default device is CPU. CUDA is touched only with an explicit device request.
See NN_WZW_DIRECT.md for conventions, measured results and unresolved gates.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch


def device_tensor(value, device="cpu", complex_=False):
    if isinstance(value, np.ndarray) and not value.flags.writeable:
        value = value.copy()
    return torch.as_tensor(value, dtype=torch.complex128 if complex_ else
                           torch.float64, device=device)


@dataclass(frozen=True)
class MatrixGroup:
    """An anti-Hermitian basis; -tr(T_a T_b)=delta_ab/2.

    trace_index converts defining trace to the basic invariant form. SO(n>=5)
    uses half the vector trace, SO(3) one quarter, and SU and compact Sp use
    the defining trace. SO(4) has two simple factors. SO node
    measure is covered, but a single global log misses worldsheet winding.
    """
    name: str
    family: str
    size: int
    generators: np.ndarray
    trace_index: float = 1.0

    @property
    def dimension(self):
        return len(self.generators)


def compact_group(family="SU", size=2):
    """SU(size), SO(size), or Sp(size) in a 2*size dimensional matrix rep.

    These are matrix dimensions for SU/SO and quaternionic rank for Sp.
    The algebra is constructed as matrices, without root/Coxeter tables.
    """
    family = family.upper()
    if not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError("size must be a positive integer")
    if family == "SU" and size < 2 or family == "SO" and size < 3:
        raise ValueError("require SU size >=2 or SO size >=3")
    basis = []
    if family in ("SU", "SO"):
        n = size
        for i in range(n):
            for j in range(i + 1, n):
                a = np.zeros((n, n), complex)
                a[i, j], a[j, i] = 0.5, -0.5
                basis.append(a)
                if family == "SU":
                    a = np.zeros((n, n), complex)
                    a[i, j] = a[j, i] = 0.5j
                    basis.append(a)
        if family == "SU":
            for m in range(1, n):
                a = np.zeros((n, n), complex)
                a[np.arange(m), np.arange(m)] = 1j
                a[m, m] = -m * 1j
                basis.append(a / np.sqrt(2 * m * (m + 1)))
    elif family == "SP":
        n = size
        # u(n) block A and complex symmetric block B generate usp(2n).
        abasis = []
        for i in range(n):
            a = np.zeros((n, n), complex)
            a[i, i] = 1j
            abasis.append(a)
            for j in range(i + 1, n):
                a = np.zeros((n, n), complex)
                a[i, j], a[j, i] = 1, -1
                abasis.append(a)
                a = np.zeros((n, n), complex)
                a[i, j] = a[j, i] = 1j
                abasis.append(a)
        for a in abasis:
            zero = np.zeros_like(a)
            basis.append(np.block([[a, zero], [zero, a.conj()]]))
        for i in range(n):
            for j in range(i, n):
                for phase in (1, 1j):
                    b = np.zeros((n, n), complex)
                    b[i, j] = b[j, i] = phase
                    zero = np.zeros_like(b)
                    basis.append(np.block([[zero, b], [-b.conj(), zero]]))
        basis = [a / np.sqrt(2 * np.vdot(a, a).real) for a in basis]
    else:
        raise ValueError("supported compact families: SU, SO, SP")
    trace_index = (0.25 if size == 3 else 0.5) if family == "SO" else 1.0
    return MatrixGroup(f"{family}({size})", family, len(basis[0]),
                       np.asarray(basis), trace_index)


def _eigen_data(x):
    angles, vectors = torch.linalg.eigh(-1j * x)
    delta = angles[..., None, :] - angles[..., :, None]
    return angles, vectors, delta


def _phi(delta):
    """Integral_0^1 exp(i*s*delta) ds, regular at coincident eigenvalues."""
    return torch.exp(0.5j * delta) * torch.sinc(delta / (2 * math.pi))


def group_exp(x):
    """Matrix exponential for an anti-Hermitian field, batched on any device."""
    angles, vectors, _ = _eigen_data(x)
    return (vectors * torch.exp(1j * angles)[..., None, :]) @ vectors.mH


def maurer_cartan(x, dx):
    """exp(-X) d exp(X), evaluated via the exact exponential differential.

    x: (...,n,n); dx: (...,directions,n,n). No finite-difference derivative.
    """
    _, vectors, delta = _eigen_data(x)
    d = vectors.mH.unsqueeze(-3) @ dx @ vectors.unsqueeze(-3)
    a = _phi(delta).unsqueeze(-3) * d
    return vectors.unsqueeze(-3) @ a @ vectors.mH.unsqueeze(-3)


def log_haar_density(x, group):
    """Node pullback |det dexp_X| in a one-to-one logarithm cell.

    Returns one log density per leading index and a global chart-valid flag.
    The SU determinant follows from the two real off-diagonal directions per
    eigenvalue pair. Other families explicitly project dexp onto their algebra.
    This is differential geometry of the NN output map, not a WZW correlator.
    """
    angles, u, delta = _eigen_data(x)
    if group.family == "SU":
        inside = torch.all(angles[..., -1] - angles[..., 0] < 2 * math.pi)
        i, j = torch.triu_indices(group.size, group.size, 1, device=x.device)
        vals = torch.sinc(delta[..., i, j] / (2 * math.pi))
        logj = 2 * torch.sum(torch.log(torch.abs(vals)), dim=-1)
    else:
        inside = torch.all(torch.abs(angles) < math.pi)
        t = device_tensor(group.generators, str(x.device), complex_=True)
        d = u.mH.unsqueeze(-3) @ t @ u.unsqueeze(-3)
        # <T_a, dexp(T_b)> in an orthonormal real coefficient basis.
        jac = 2 * torch.einsum("...aij,...bij->...ab", d.conj(),
                              _phi(delta).unsqueeze(-3) * d).real
        sign, logj = torch.linalg.slogdet(jac)
        inside = inside & torch.all(sign != 0)
    valid = bool(inside.item()) and bool(torch.isfinite(logj).all().item())
    return logj, valid


def boundary_vertices(surface):
    counts = {}
    for face in surface.faces:
        for a, b in zip(face, np.roll(face, -1)):
            edge = tuple(sorted((int(a), int(b))))
            counts[edge] = counts.get(edge, 0) + 1
    return np.asarray(sorted({v for e, count in counts.items() if count == 1
                              for v in e}), dtype=int)


def feature_matrix(surface, basis="hat", width=None, identity_boundary=False):
    """Fixed hidden features; trainable/output weights carry the field ensemble.

    Hat functions are piecewise-linear NN activations. Spectral features are
    the same finite-element space in a mass-orthonormal Laplace basis. Fourier
    features are sampled on torus nodes then interpolated by the same elements.
    This makes full-width representations comparable at an identical regulator.
    """
    v = len(surface.vertices)
    free = np.ones(v, bool)
    if identity_boundary:
        free[boundary_vertices(surface)] = False
    nfree = int(free.sum())
    if width is not None and (isinstance(width, bool) or
            not isinstance(width, (int, np.integer))):
        raise ValueError("width must be an integer")
    width = nfree if width is None else int(width)
    if not 1 <= width <= nfree:
        raise ValueError("width must lie between 1 and the number of free nodes")
    if basis == "hat":
        if width != nfree:
            raise ValueError("hat basis uses all free vertices")
        return np.eye(v)[:, free], free
    if basis == "spectral":
        mass = np.asarray(surface.masses)[free]
        stiff = np.asarray(surface.stiffness)[np.ix_(free, free)]
        invsqrt = 1 / np.sqrt(mass)
        _, u = np.linalg.eigh(invsqrt[:, None] * stiff * invsqrt[None, :])
        out = np.zeros((v, width))
        out[free] = invsqrt[:, None] * u[:, :width]
        return out, free
    if basis == "fourier":
        if not np.all(free) or surface.metadata.get("construction") != "flat_torus":
            raise ValueError("Fourier basis currently requires a closed flat torus")
        uv = surface.metadata.get("uv")
        if uv is None:
            raise ValueError("Fourier basis requires torus metadata['uv']")
        uv = np.asarray(uv)
        # Rank-revealing real Fourier columns, with no duplicated Nyquist mode.
        cols = [np.ones(v)]
        n = int(round(np.sqrt(v)))
        for p, q in sorted(((p, q) for p in range(-n, n + 1)
                            for q in range(-n, n + 1) if p or q),
                           key=lambda t: (t[0] ** 2 + t[1] ** 2, t)):
            arg = 2 * np.pi * (p * uv[:, 0] + q * uv[:, 1])
            for col in (np.cos(arg), np.sin(arg)):
                if len(cols) >= width:
                    break
                # Weighted Gram-Schmidt also puts representations on equal scale.
                col = col.copy()
                for old in cols:
                    col -= old * (np.dot(surface.masses * old, col)
                                  / np.dot(surface.masses * old, old))
                norm = np.sqrt(np.dot(surface.masses, col * col))
                if norm > 1e-9:
                    cols.append(col / norm)
            if len(cols) >= width:
                break
        if len(cols) != width:
            raise ArithmeticError("Fourier collocation did not span the node space")
        cols[0] /= np.sqrt(np.sum(surface.masses))
        return np.column_stack(cols), free
    raise ValueError("basis must be hat, spectral, or fourier")


class DirectWZW:
    """Finite compact NN field and its interacting action.

    'haar' requires a square invertible collocation map on free nodes. A
    truncated basis supports only an explicitly named Gaussian NN prior here;
    it is not silently assigned the full WZW functional measure.
    """
    def __init__(self, surface, group=None, level=1, basis="hat", width=None,
                 measure="haar", identity_boundary=False, radial_order=4,
                 triangle_order=3, device="cpu", prior_scale=1.0):
        if not isinstance(level, (int, np.integer)) or level < 1:
            raise ValueError("compact experiments require a positive integer level")
        if radial_order < 1 or triangle_order not in (1, 3):
            raise ValueError("radial_order >=1 and triangle_order in {1,3} required")
        if prior_scale <= 0 or not np.isfinite(prior_scale):
            raise ValueError("prior_scale must be finite and positive")
        if str(device).split(':')[0] not in ("cpu", "cuda", "xpu"):
            raise ValueError("supported torch devices: cpu, cuda, xpu")
        self.surface, self.group = surface, group or compact_group()
        if self.group.family == "SO" and self.group.size == 3 and level % 2:
            raise ValueError("ordinary bosonic SO(3) WZ theory requires an even "
                             "level in the A1 basic-trace normalization")
        self.level, self.device, self.measure = level, str(device), measure
        self.prior_scale = float(prior_scale)
        self.basis, self.identity_boundary = basis, bool(identity_boundary)
        self.features, self.free = feature_matrix(surface, basis, width,
                                                  identity_boundary)
        if len(boundary_vertices(surface)) and not identity_boundary:
            raise ValueError("boundary action requires identity_boundary=True; "
                             "general branes require a relative WZ term")
        self.width, self.d = self.features.shape[1], self.group.dimension
        if measure not in ("haar", "gaussian"):
            raise ValueError("measure must be haar or gaussian")
        if measure == "haar" and (self.width != int(self.free.sum()) or
                np.linalg.matrix_rank(self.features[self.free]) != self.width):
            raise ValueError("Haar pullback requires full invertible collocation")
        self.t = device_tensor(self.group.generators, device, complex_=True)
        self.b = device_tensor(self.features, device)
        self.faces = torch.tensor(surface.faces, dtype=torch.long, device=device)
        self.area = device_tensor(surface.areas, device)
        self.grad = device_tensor(surface.gradients, device)
        if triangle_order == 1:
            bary = [[1/3, 1/3, 1/3]]
        else:
            bary = [[2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]]
        self.bary = device_tensor(bary, device)
        nodes, weights = np.polynomial.legendre.leggauss(radial_order)
        self.radial = list(zip((nodes + 1) / 2, weights / 2))
        self.radial_order, self.triangle_order = radial_order, triangle_order

    @property
    def weight_shape(self):
        return (self.width, self.d)

    def node_algebra(self, weights):
        w = device_tensor(weights, self.device)
        if tuple(w.shape) != self.weight_shape or not torch.isfinite(w).all():
            raise ValueError(f"finite weights with shape {self.weight_shape} required")
        return torch.einsum("va,aij->vij", (self.b @ w).to(self.t.dtype), self.t)

    def node_field(self, weights):
        return group_exp(self.node_algebra(weights))

    def _quadrature_algebra(self, x):
        xf = x[self.faces]
        xq = torch.einsum("qv,fvij->fqij", self.bary.to(x.dtype), xf)
        dx = torch.einsum("fvd,fvij->fdij", self.grad.to(x.dtype), xf)
        return xq, dx[:, None].expand(-1, len(self.bary), -1, -1, -1)

    @torch.no_grad()
    def evaluate(self, weights, observables=False):
        x = self.node_algebra(weights)
        if self.measure == "haar":
            logj, valid = log_haar_density(x[self.free], self.group)
            if not valid:
                return {"log_density": -math.inf, "chart_valid": False}
            logbase = float(logj.sum().item())
        else:
            w = device_tensor(weights, self.device)
            logbase = -float((w * w).sum().item()) / (2 * self.prior_scale**2)
        xq, dx = self._quadrature_algebra(x)
        angles, u, delta = _eigen_data(xq)
        d = u.mH.unsqueeze(-3) @ dx @ u.unsqueeze(-3)
        a = _phi(delta).unsqueeze(-3) * d
        traa = torch.einsum("fqdij,fqdji->fq", a, a).real
        kinetic = -self.level * self.group.trace_index / (8 * math.pi) * (
            self.area * traa.mean(dim=1)).sum()
        wz = torch.zeros((), dtype=torch.float64, device=self.device)
        for radial, weight in self.radial:
            at = radial * _phi(radial * delta).unsqueeze(-3) * d
            comm = at[..., 0, :, :] @ at[..., 1, :, :] \
                   - at[..., 1, :, :] @ at[..., 0, :, :]
            tr3 = torch.sum(1j * angles * torch.diagonal(comm, dim1=-2,
                                                       dim2=-1), dim=-1).real
            wz += weight * (self.area * tr3.mean(dim=1)).sum()
        gamma = self.group.trace_index * wz / (4 * math.pi)
        result = {"log_density": logbase - float(kinetic.item()),
                  "log_measure": logbase, "kinetic": float(kinetic.item()),
                  "gamma": float(gamma.item()), "chart_valid": True,
                  "phase": np.exp(-1j * self.level * float(gamma.item()))}
        if observables:
            # Metric-response bare T. Renormalization is NOT fixed by a known c.
            az = (a[..., 0, :, :] - 1j * a[..., 1, :, :]) / 2
            stress = self.level * self.group.trace_index / 2 * torch.einsum(
                "fqij,fqji->fq", az, az)
            stress = stress.mean(dim=1)
            # Covariant frame-dependent current; retain each face frame in output.
            aglobal = u.unsqueeze(-3) @ a @ u.mH.unsqueeze(-3)
            azglobal = (aglobal[..., 0, :, :] - 1j * aglobal[..., 1, :, :]) / 2
            current = -self.level * azglobal.mean(dim=1)
            result.update(stress=stress.cpu().numpy(),
                          current=current.cpu().numpy(),
                          field=group_exp(x).cpu().numpy())
        return result

    def metadata(self):
        return {"group": self.group.name, "dimension": self.d, "level": self.level,
                "surface": self.surface.name, "topology": self.surface.topology(),
                "basis": self.basis, "width": self.width, "measure": self.measure,
                "identity_boundary": self.identity_boundary,
                "radial_order": self.radial_order, "triangle_order": self.triangle_order,
                "device": self.device, "prior_scale": self.prior_scale,
                "continuum_validated": False, "ward_normalized": False,
                "global_wz_validated": False,
                "simple_algebra": not (self.group.family == "SO" and self.group.size == 4),
                "winding_sectors_complete": self.group.family != "SO"}


def sample(model, samples=128, burn=128, thin=1, chains=4, step=0.25,
           seed=20260909, adapt=True, retain_weights=False, progress=None):
    """Symmetric node-space random-walk Metropolis for |exp(-S)| dHaar.

    Proposals are transported through the inverse hidden-feature matrix so
    full-width basis comparisons use exactly the same node-space Markov law.
    The imaginary WZ action is retained through complex phase reweighting.
    Adaptation occurs only during warmup. Independent generators per chain.
    """
    if min(samples, chains, thin) < 1 or burn < 0 or step <= 0:
        raise ValueError("positive samples/chains/thin/step and nonnegative burn required")
    out: dict[str, Any] = {key: [] for key in ("stress", "current", "field", "phase",
                                             "kinetic", "gamma", "log_measure")}
    out["acceptance"], out["final_step"] = [], []
    out["weights"] = []
    inverse = np.linalg.inv(model.features[model.free]) if model.width == \
        int(model.free.sum()) else None
    for ci, child_seed in enumerate(np.random.SeedSequence(seed).spawn(chains)):
        rng = np.random.default_rng(child_seed)
        # Overdispersed starts make between-chain disagreement visible.
        initial_scale = (0.2 + 1.8 * ci / max(chains - 1, 1)) / np.sqrt(model.group.size)
        w = rng.normal(scale=initial_scale, size=model.weight_shape)
        if inverse is not None:
            w = inverse @ w
        now = model.evaluate(w)
        while not now["chart_valid"]:
            w *= 0.5
            now = model.evaluate(w)
        local_step, accepted, warm_accepted = float(step), 0, 0
        chain = {key: [] for key in out if key not in ("acceptance", "final_step")}
        for it in range(burn + samples * thin):
            # One node (or one feature if truncated) and all algebra components.
            index = rng.integers(model.width)
            delta = rng.normal(size=model.d) * local_step / np.sqrt(model.d)
            proposal = w.copy()
            if inverse is None:
                proposal[index] += delta
            else:
                proposal += inverse[:, index, None] * delta[None, :]
            candidate = model.evaluate(proposal)
            accept = np.log(rng.random()) < candidate["log_density"] - now["log_density"]
            if accept:
                w, now = proposal, candidate
            if it < burn:
                warm_accepted += int(accept)
                if adapt and (it + 1) % 32 == 0:
                    local_step *= np.exp(np.clip(warm_accepted / 32 - 0.45, -.25, .25))
                    warm_accepted = 0
            else:
                accepted += int(accept)
                if (it - burn + 1) % thin == 0:
                    measured = model.evaluate(w, observables=True)
                    for key in chain:
                        if key == "weights":
                            if retain_weights:
                                chain[key].append(w.copy())
                        else:
                            chain[key].append(measured[key])
        for key in chain:
            out[key].append(np.asarray(chain[key]))
        out["acceptance"].append(accepted / (samples * thin))
        out["final_step"].append(local_step)
        if progress:
            progress(ci + 1, chains)
    out = {key: np.asarray(value) for key, value in out.items()}
    out["metadata"] = dict(model.metadata(), samples=samples, burn=burn, thin=thin,
                           chains=chains, initial_step=step, seed=seed,
                           independent_chain_seeds=True, initialization="dispersed_log_coordinates",
                           sample_unit="single-node Metropolis proposal")
    return out


def sl2r_iwasawa(theta, rho, shear):
    """Direct real matrix output K(theta) A(rho) N(shear), not a sampler.

    theta may be unwrapped, but the matrix alone forgets its cover lift.
    """
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, s], [-s, c]])
    diagonal = np.diag([np.exp(rho), np.exp(-rho)])
    upper = np.array([[1., shear], [0., 1.]])
    return rotation @ diagonal @ upper


def noncompact_diagnostics(surface, amplitudes=(0, 1, 2, 4, 8), level=3):
    """Evaluate the SL(2,R) action on an explicit one-neuron family.

    X=s*f*H, H=diag(1,-1)/2. Commutators vanish, so Gamma=0 and
    the real action is computed from gradients, with no correlator oracle.
    Its negative quadratic direction precludes this real-contour importance
    sampler. Replacing tr by a Frobenius norm would change the theory.
    """
    if level <= 0 or len(surface.vertices) < 2:
        raise ValueError("positive level and nontrivial surface required")
    f = surface.spectral_features(2)[:, 1]
    grad = np.einsum("fvd,fv->fd", surface.gradients, f[surface.faces])
    norm = np.sum(surface.areas * np.sum(grad**2, axis=1))
    h = np.diag([.5, -.5])
    amps = np.asarray(amplitudes, float)
    action = -level / (8 * np.pi) * np.trace(h @ h) * amps**2 * norm
    generators = np.array([h, [[0, .5], [.5, 0]], [[0, .5], [-.5, 0]]])
    metric = -np.einsum("aij,bji->ab", generators, generators)
    return {"amplitudes": amps.tolist(), "kinetic_action": action.tolist(),
            "invariant_metric_eigenvalues": np.linalg.eigvalsh(metric).tolist(),
            "wz_phase": [1.] * len(amps), "sampled_correlators": False,
            "reason": "Unbounded real action and infinite target zero-mode volume; "
                      "a contour and a noncompact IR prescription are required.",
            "ads_cft_validated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "study", "sample", "noncompact"))
    parser.add_argument("--output", default="output/direct_wzw")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--burn", type=int, default=128)
    parser.add_argument("--thin", type=int, default=4)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--family", choices=("SU", "SO", "SP"), default="SU")
    parser.add_argument("--size", type=int, default=2)
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--surface", choices=("torus", "sphere", "plane", "genus"), default="torus")
    parser.add_argument("--resolution", type=int, default=4)
    parser.add_argument("--genus", type=int, default=2)
    parser.add_argument("--basis", choices=("hat", "spectral", "fourier"), default="hat")
    parser.add_argument("--width", type=int)
    parser.add_argument("--measure", choices=("haar", "gaussian"), default="haar")
    args = parser.parse_args()
    # Avoid initializing any accelerator unless explicitly selected.
    torch.set_num_threads(1)
    from direct_wzw_experiments import run_experiments
    run_experiments(**vars(args))


if __name__ == "__main__":
    main()
