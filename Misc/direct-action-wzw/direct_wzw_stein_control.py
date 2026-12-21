"""Gaussian-Poisson control variate identities and an independent compact toy.

No WZW benchmark is used.  The toy tests integration by parts for a positive
Haar-like measure with an optional complex phase. It is not a WZW simulation.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from direct_wzw_planar_control import _write_json, protocol_hash


def quartic_poisson_data(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, complex]:
    """For symmetric A,B return C and E0 for O0=(q.T A q)(q.T B q)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or b.shape != a.shape:
        raise ValueError("equal-size square matrices required")
    if not np.allclose(a, a.T) or not np.allclose(b, b.T):
        raise ValueError("ordinary symmetric, not Hermitian, matrices required")
    c = 2*np.trace(a)*b + 2*np.trace(b)*a + 4*(a@b+b@a)
    e0 = np.trace(a)*np.trace(b) + 2*np.trace(a@b)
    return c, e0


def quartic_poisson(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[complex, np.ndarray]:
    """Return f and grad(f), where (Delta-q.grad)f=O0-E0.

    Gradients are ordinary algebraic derivatives; complex conjugation would
    be incorrect for holomorphic stress products.
    """
    q, a, b = np.asarray(q), np.asarray(a), np.asarray(b)
    c, _ = quartic_poisson_data(a, b)
    aq, bq, cq = a@q, b@q, c@q
    qa, qb = q@aq, q@bq
    f = -qa*qb/4 - q@cq/8
    gradient = -(aq*qb+bq*qa)/2 - cq/4
    return f, gradient


def toy_quadrature(order: int, scale: float, quartic: float, phase: float) -> dict:
    """Compact q interval with J(scale*q)=(sin(scale*q)/(scale*q))^2.

    U=q^2/2+quartic*q^4/4-log J, S=U+i*phase*q^3.  Both boundaries
    have quadratic Haar zeros.  O_full=q^4+0.025*q^6; O0=q^4.
    The complex ratio's iid asymptotic mean-square error includes its random
    denominator, rather than treating a reweighted numerator alone.
    """
    if scale <= 0 or quartic < 0 or not all(np.isfinite([scale, quartic, phase])):
        raise ValueError("finite scale>0 and quartic>=0 required")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    q = (np.pi/scale)*nodes
    weights = weights*np.pi/scale
    x = scale*q
    jacobian = np.sinc(x/np.pi)**2
    positive = np.exp(-q*q/2-quartic*q**4/4)*jacobian
    probability = weights*positive
    probability /= probability.sum()
    reweight = np.exp(-1j*phase*q**3)
    denominator = probability@reweight
    # d[-log J]/dq is evaluated through its regular small-x series.
    score_haar = np.empty_like(x)
    small = np.abs(x) < 1e-3
    score_haar[small] = 2*scale*(x[small]/3+x[small]**3/45+2*x[small]**5/945)
    score_haar[~small] = -2*scale*(1/np.tan(x[~small])-1/x[~small])
    score_difference = quartic*q**3+score_haar+3j*phase*q**2
    observable = q**4+.025*q**6
    fprime = -q**3-3*q
    control = observable-q**4+3+score_difference*fprime
    reference = probability@(reweight*observable)/denominator
    estimate = probability@(reweight*control)/denominator
    # Influence function for a self-normalized complex reweighted mean.
    variance_raw = probability@(np.abs(reweight*(observable-reference)/denominator)**2)
    variance_control = probability@(np.abs(reweight*(control-reference)/denominator)**2)
    return {"order": order, "scale": scale, "quartic": quartic, "phase": phase,
            "reference": reference, "controlled": estimate,
            "absolute_mean_discrepancy": float(abs(reference-estimate)),
            "absolute_mean_phase": float(abs(denominator)),
            "iid_complex_ratio_variance_raw": float(variance_raw),
            "iid_complex_ratio_variance_control": float(variance_control),
            "variance_reduction_factor": float(variance_raw/variance_control),
            "q": q, "quadrature_probability": probability,
            "phase_weight": reweight, "observable": observable, "controlled_observable": control}


def run(output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"model": "one-dimensional compact Haar-like nonGaussian integration-by-parts toy, not WZW",
                "scales": [.15, .35], "quartic_couplings": [0., .01], "phase_couplings": [0., .02],
                "orders": [128, 256], "observable": "q^4+0.025q^6",
                "acceptance": {"absolute_mean_identity_error": 1e-8,
                               "order_refinement_absolute_error": 1e-8},
                "variance": "iid complex ratio influence variance under positive proposal, including denominator",
                "known_wzw_values_used": False}
    _write_json(output / "protocol.json", {"protocol": protocol, "sha256": protocol_hash(protocol)})
    rows = []
    for scale in protocol["scales"]:
        for coupling in protocol["quartic_couplings"]:
            for phase in protocol["phase_couplings"]:
                values = [toy_quadrature(order, scale, coupling, phase) for order in protocol["orders"]]
                exact = values[-1]
                path = output / f"toy_s{scale:g}_l{coupling:g}_p{phase:g}.npz"
                arrays = {key: value for key, value in exact.items() if isinstance(value, np.ndarray)}
                np.savez_compressed(path, **arrays)
                row = {key: value for key, value in exact.items() if not isinstance(value, np.ndarray)}
                row["refinement_reference_change"] = float(abs(values[0]["reference"]-exact["reference"]))
                row["raw"] = str(path)
                row["identity_and_quadrature_pass"] = (row["absolute_mean_discrepancy"] < 1e-8
                                                      and row["refinement_reference_change"] < 1e-8)
                rows.append(row)
    result = {"scope": "Stein identity validated on compact nonGaussian toy, WZW variance performance untested",
              "protocol_sha256": protocol_hash(protocol),
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "cases": rows}
    _write_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.output)
    for row in result["cases"]:
        print(row["scale"], row["quartic"], row["phase"], row["absolute_mean_discrepancy"],
              row["variance_reduction_factor"], row["identity_and_quadrature_pass"])


if __name__ == "__main__":
    main()
