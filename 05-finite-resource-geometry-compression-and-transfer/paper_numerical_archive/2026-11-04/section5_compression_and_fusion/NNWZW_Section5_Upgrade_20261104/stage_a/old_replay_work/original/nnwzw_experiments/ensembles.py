"""Experiment ensembles for singular-reference and finite-feature diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import hard_cutoff_modes, smooth_cutoff_weight


@dataclass(frozen=True)
class EnsembleSpec:
    """Common parameters for one ensemble run."""

    backend: str = "finite_features"
    N: int = 64
    n_samples: int = 128
    seed: int = 1234
    cutoff: str = "smooth"
    cutoff_scale: float | None = None


class BaseEnsemble:
    """Base class for reproducible numerical ensembles."""

    def __init__(self, spec: EnsembleSpec):
        self.spec = spec
        self.rng = np.random.default_rng(spec.seed)

    @property
    def finite_width_amplitude(self) -> float:
        return 0.0

    def jet_perturbation(
        self,
        label: str,
        shape: tuple[int, ...],
        scale: float = 1.0,
    ) -> np.ndarray:
        """Deterministic complex perturbation used in finite-width jet tests."""

        del label
        del shape
        del scale
        return np.zeros(shape, dtype=complex)


class GaussianReferenceEnsemble(BaseEnsemble):
    """Exact singular-reference backend for algebra/readout debugging."""

    def sample_su2_free_fields(self, points: np.ndarray, k: int) -> dict[str, np.ndarray]:
        """Sample a high-cutoff Gaussian reference for nonlocal diagnostics.

        Singular OPE tests use exact reference jets. For diagnostics that need
        actual sample arrays, this delegates to the paired finite-feature
        sampler with a large deterministic cutoff so both backends expose the
        same shape and field names.
        """

        ref_spec = EnsembleSpec(
            backend="finite_features",
            N=max(2048, self.spec.N),
            n_samples=self.spec.n_samples,
            seed=self.spec.seed,
            cutoff="smooth",
            cutoff_scale=max(24.0, self.spec.cutoff_scale or 0.0),
        )
        return FiniteFeatureEnsemble(ref_spec).sample_su2_free_fields(points, k)


class FiniteFeatureEnsemble(BaseEnsemble):
    """Explicit finite-feature backend with paired beta-gamma and LK boson modes."""

    @property
    def finite_width_amplitude(self) -> float:
        # A small deterministic head error plus Monte Carlo sampling scale.
        return 1.0 / np.sqrt(max(self.spec.N, 1)) + 0.5 / np.sqrt(max(self.spec.n_samples, 1))

    def jet_perturbation(
        self,
        label: str,
        shape: tuple[int, ...],
        scale: float = 1.0,
    ) -> np.ndarray:
        # Use a label-derived seed so repeated calls are stable across finite
        # differences and across scripts.
        label_seed = sum((i + 1) * ord(ch) for i, ch in enumerate(label))
        rng = np.random.default_rng(self.spec.seed + 7919 * label_seed + self.spec.N)
        raw = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        return raw * (scale * self.finite_width_amplitude / np.sqrt(2.0))

    def _modes_and_weights(self) -> tuple[np.ndarray, np.ndarray]:
        cutoff = self.spec.cutoff_scale
        if cutoff is None:
            cutoff = max(4.0, np.sqrt(float(self.spec.N)))
        modes = hard_cutoff_modes(self.spec.N, int(np.ceil(cutoff)))
        if self.spec.cutoff == "hard":
            weights = np.ones_like(modes)
        elif self.spec.cutoff == "smooth":
            weights = smooth_cutoff_weight(modes, cutoff)
        else:
            raise ValueError(f"unknown cutoff scheme: {self.spec.cutoff}")
        weights = weights / np.sqrt(np.mean(weights**2) + 1.0e-15)
        return modes, weights

    def sample_su2_free_fields(self, points: np.ndarray, k: int) -> dict[str, np.ndarray]:
        """Sample beta, gamma, dgamma, phi, and dphi on angular points.

        The basis is the same paired Fourier construction used by the older
        finite-N tests. It is meant for finite-width diagnostics away from
        coincident points; singular coefficients are still extracted by local
        Laurent regressions.
        """

        del k
        points = np.asarray(points, dtype=complex)
        theta = np.angle(points)
        modes, weights = self._modes_and_weights()
        n_modes = len(modes)
        rng = np.random.default_rng(self.spec.seed + 100_003 + self.spec.N)

        # Draw feature indices with replacement so the requested width N is the
        # true number of neurons/features.
        idx = rng.integers(0, n_modes, size=self.spec.N)
        m = modes[idx]
        wt = weights[idx]
        basis = wt[:, None] * np.exp(1j * np.outer(m, theta))
        dbasis = 1j * m[:, None] * basis

        inv = 1.0 / np.sqrt(self.spec.N)
        a = (rng.standard_normal((self.spec.n_samples, self.spec.N)) + 1j * rng.standard_normal((self.spec.n_samples, self.spec.N))) / np.sqrt(2.0)
        c = (rng.standard_normal((self.spec.n_samples, self.spec.N)) + 1j * rng.standard_normal((self.spec.n_samples, self.spec.N))) / np.sqrt(2.0)

        gamma = inv * (a @ basis)
        beta = inv * (np.conj(a) @ dbasis)
        dgamma = inv * (a @ dbasis)

        phi = inv * (c @ basis + np.conj(c) @ np.conj(basis))
        dphi = inv * (c @ dbasis - np.conj(c) @ np.conj(dbasis))
        return {
            "beta": beta,
            "gamma": gamma,
            "dgamma": dgamma,
            "phi": phi,
            "dphi": dphi,
        }


def make_ensemble(spec: EnsembleSpec) -> BaseEnsemble:
    """Factory for CLI backend names."""

    if spec.backend == "gaussian_reference":
        return GaussianReferenceEnsemble(spec)
    if spec.backend == "finite_features":
        return FiniteFeatureEnsemble(spec)
    raise ValueError(f"unknown backend: {spec.backend}")
