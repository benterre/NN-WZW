"""True finite-element metric stress at fixed physical planar probes.

This supplements, and does not overwrite, the gradient-first Gaussian control.
The stress here squares each face derivative before smearing the composite.
It is the metric response of the stated FEM action.  The earlier gradient-first
operator is a different shrinking-footprint composite at finite cutoff.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from direct_wzw_surfaces import Surface, plane_patch
from direct_wzw_planar_control import (_write_json, default_protocol, interior_indices,
                                       pole_fit, probe_pairs, protocol_hash)


def probe_face_weights(surface: Surface, points: np.ndarray) -> np.ndarray:
    """P x F weights: interpolate equal-area two-face cell averages.

    For a face stress expressed in its local frame, rotate by exp(-2i alpha)
    before applying these weights. For a holomorphic current use exp(-i alpha).
    The same fixed physical positions apply to every mesh in the protocol.
    """
    n, length = int(surface.metadata["n"]), float(surface.metadata["length"])
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("finite points with shape (P,2) required")
    q = (points + length / 2) / (length / n) - .5
    lower = np.floor(q).astype(int)
    if np.any(lower < 0) or np.any(lower + 1 >= n):
        raise ValueError("probes need a full cell-centre interpolation footprint")
    fraction = q - lower
    out = np.zeros((len(points), len(surface.faces)))
    rows = np.arange(len(points))
    for dx in (0, 1):
        for dy in (0, 1):
            weight = ((fraction[:, 0] if dx else 1-fraction[:, 0])
                      * (fraction[:, 1] if dy else 1-fraction[:, 1])) / 2
            cells = (lower[:, 1]+dy)*n+lower[:, 0]+dx
            out[rows, 2*cells] += weight
            out[rows, 2*cells+1] += weight
    return out


def smear_local_face_stress(surface: Surface, points: np.ndarray, stress: np.ndarray) -> np.ndarray:
    """Apply spin-two frame transport then the metric-source probe weights.

    stress has shape (..., F), as in the legacy nn_wzw_direct observables.
    The new SU2Plane HMC observables are already GLOBAL-frame quantities: use
    stress @ probe_face_weights(surface, points).T directly for those arrays.
    Output has shape (..., P). No finite-cutoff square-of-average is introduced.
    """
    stress = np.asarray(stress)
    if stress.shape[-1] != len(surface.faces):
        raise ValueError("last stress dimension must equal the number of faces")
    alpha = np.asarray(surface.metadata["frame_angles"])
    return (stress * np.exp(-2j*alpha)) @ probe_face_weights(surface, points).T


def global_face_derivatives(surface: Surface, selected: np.ndarray) -> np.ndarray:
    """D_z of interior nodal features on selected faces in the plane frame."""
    interior = interior_indices(surface)
    inverse = np.full(len(surface.vertices), -1, dtype=int)
    inverse[interior] = np.arange(len(interior))
    alpha = np.asarray(surface.metadata["frame_angles"])[selected]
    local = surface.gradients[selected]
    # D_global=exp(-i alpha)*D_local, independently of the face orientation.
    gradients = np.exp(-1j*alpha)[:, None] * (local[:, :, 0]-1j*local[:, :, 1])/2
    out = np.zeros((len(selected), len(interior)), dtype=complex)
    for row, face in enumerate(surface.faces[selected]):
        for a, vertex in enumerate(face):
            index = inverse[vertex]
            if index >= 0:
                out[row, index] += gradients[row, a]
    return out


def metric_protocol() -> dict:
    out = default_protocol()
    out["schema"] = 2
    out["cases"] = [[24, 8.0], [36, 8.0], [48, 8.0]]
    out["sample_case"] = [24, 8.0]
    out["sample_seeds"] = [510619, 720913]
    out["stress"] = "T_p=sum_f W_pf[-k sum_a (D_face u_a)^2]; exact FEM metric response then smearing"
    out["derivative"] = "D_face=exp(-i alpha_f)*(grad_local_x-i grad_local_y)/2"
    out["negative_controls"] = ["omit factor 1/2: independent metric-source check rejects this normalization", "gradient-first composite as a separate regulator"]
    out["source_response"] = "delta g^{xx}=eps, delta g^{yy}=-eps, delta g^{xy}=-i eps: T_f=-(pi/area_f) dS/deps_f"
    out["comparison_status"] = "operator audit repair; old gradient-first raw evidence preserved"
    return out


def metric_case(source: Path, output: Path, n: int, length: float, protocol: dict) -> dict:
    surface = plane_patch(n, length)
    with np.load(source / f"n{n}_L{length:g}.npz") as raw:
        covariance = raw["coefficient_covariance"]
        old_tt = raw["connected_tt"]
        old_current = raw["pair_current"]
        eligible = raw["eligible"]
    points, z, groups, _ = probe_pairs(protocol)
    weights_full = probe_face_weights(surface, points)
    selected = np.flatnonzero(np.any(weights_full != 0, axis=0))
    weights = weights_full[:, selected]
    derivative = global_face_derivatives(surface, selected)
    face_covariance = derivative @ covariance @ derivative.T
    level, dim = float(protocol["level"]), int(protocol["coordinate_networks"])
    stress_covariance = 2*level**2*dim * weights @ (face_covariance**2) @ weights.T
    current_covariance = weights @ face_covariance @ weights.T
    index = np.arange(len(z))
    tt = stress_covariance[2*index, 2*index+1]
    current = current_covariance[2*index, 2*index+1]
    if not np.allclose(current, old_current, atol=1e-12, rtol=1e-10):
        raise ArithmeticError("independent face route fails the existing current covariance check")
    path = output / f"n{n}_L{length:g}.npz"
    np.savez_compressed(path, coefficient_covariance=covariance, selected_faces=selected,
                        face_weights=weights, face_derivative=derivative, z=z, points=points,
                        groups=groups, eligible=eligible, face_covariance=face_covariance,
                        connected_tt=tt, gradient_first_tt=old_tt, pair_current=current,
                        stress_covariance=stress_covariance, current_covariance=current_covariance)
    local = 2*z**4*tt
    angular = []
    for ir, r in enumerate(protocol["separations"]):
        coefficients = np.array([local[np.all(groups == (ir, ia), axis=1)].mean()
                                 for ia in range(len(protocol["angles"]))])
        angular.append({"separation": r, "coefficients": coefficients,
                        "mean": coefficients.mean(),
                        "relative_spread": float(np.max(np.abs(coefficients-coefficients.mean()))
                                                 / max(abs(coefficients.mean()), 1e-300))})
    return {"case": f"n{n}_L{length:g}", "n": n, "length": length,
            "fit_all": pole_fit(z, tt), "fit_geometric_window": pole_fit(z[eligible], tt[eligible]),
            "gradient_first_fit": pole_fit(z, old_tt), "angular": angular,
            "current_route_max_discrepancy": float(np.max(np.abs(current-old_current))),
            "raw": str(path)}


def sample_metric_case(raw_path: Path, output: Path, protocol: dict) -> list[dict]:
    with np.load(raw_path) as raw:
        covariance, derivative, weights = raw["coefficient_covariance"], raw["face_derivative"], raw["face_weights"]
        exact_tt, z, eligible = raw["connected_tt"], raw["z"], raw["eligible"]
    feature = derivative @ np.linalg.cholesky(covariance)
    dim, level = int(protocol["coordinate_networks"]), float(protocol["level"])
    one_point = (-level*dim*np.einsum("fi,fi->f", feature, feature)) @ weights.T
    count, batch = int(protocol["sample_count_per_seed"]), int(protocol["sample_batch_size"])
    if count < 2*batch or count % batch:
        raise ValueError("at least two complete batches required")
    result = []
    for seed in protocol["sample_seeds"]:
        rng = np.random.default_rng(seed)
        stresses, batches = [], []
        for _ in range(count//batch):
            noise = rng.normal(size=(batch, dim, len(covariance)))
            face_du = noise @ feature.T
            stress = (-level*np.sum(face_du**2, axis=1)) @ weights.T
            centred = stress - one_point
            stresses.append(stress)
            batches.append((centred[:, ::2]*centred[:, 1::2]).mean(axis=0))
        stresses, batches = np.concatenate(stresses), np.asarray(batches)
        mean = batches.mean(axis=0)
        batch_fit = np.array([pole_fit(z, value)["coefficient"] for value in batches])
        batch_fit_window = np.array([pole_fit(z[eligible], value[eligible])["coefficient"] for value in batches])
        path = output / f"metric_samples_seed{seed}.npz"
        np.savez_compressed(path, stress=stresses, batch_tt=batches, one_point_t=one_point,
                            exact_tt=exact_tt, estimate_tt=mean, z=z, eligible=eligible,
                            batch_coefficients=batch_fit, batch_window_coefficients=batch_fit_window)
        se = [float(batch_fit.real.std(ddof=1)/np.sqrt(len(batches))),
              float(batch_fit.imag.std(ddof=1)/np.sqrt(len(batches)))]
        se_window = [float(batch_fit_window.real.std(ddof=1)/np.sqrt(len(batches))),
                     float(batch_fit_window.imag.std(ddof=1)/np.sqrt(len(batches)))]
        result.append({"seed": seed, "independent_samples": count,
                       "fit_all": pole_fit(z, mean), "fit_standard_error_real_imag": se,
                       "fit_window": pole_fit(z[eligible], mean[eligible]),
                       "window_standard_error_real_imag": se_window,
                       "exact_regulated_fit_all": pole_fit(z, exact_tt),
                       "exact_regulated_fit_window": pole_fit(z[eligible], exact_tt[eligible]),
                       "raw": str(path)})
    return result


def run(source: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("use a new output directory to preserve evidence")
    output.mkdir(parents=True, exist_ok=True)
    protocol = metric_protocol()
    _write_json(output / "protocol.json", {"protocol": protocol, "sha256": protocol_hash(protocol)})
    source_summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    # The covariance source must agree on every input used for probe selection
    # or Gaussian measure. Changing the operator does not change the ensemble.
    source_protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))["protocol"]
    for key in ("level", "coordinate_networks", "separations", "angles", "centres", "checks"):
        if source_protocol[key] != protocol[key]:
            raise ValueError(f"source protocol mismatch: {key}")
    results = []
    for n, length in protocol["cases"]:
        results.append(metric_case(source, output, n, length, protocol))
        _write_json(output / "analytic_results.json", results)
        print(results[-1]["case"], results[-1]["fit_geometric_window"], flush=True)
    n, length = protocol["sample_case"]
    samples = sample_metric_case(output / f"n{n}_L{length:g}.npz", output, protocol)
    common = []
    for i, first in enumerate(results):
        for second in results[i+1:]:
            with np.load(first["raw"]) as a, np.load(second["raw"]) as b:
                mask = a["eligible"] & b["eligible"]
                fa, fb = pole_fit(a["z"][mask], a["connected_tt"][mask]), pole_fit(b["z"][mask], b["connected_tt"][mask])
                common.append({"first": first["case"], "second": second["case"], "pairs": int(mask.sum()),
                               "first_fit": fa, "second_fit": fb,
                               "relative_change": float(abs(fa["coefficient"]-fb["coefficient"])/abs(fb["coefficient"]))})
    summary = {"scope": "Exact regulated Gaussian FEM metric-stress control; not finite-level WZW",
               "protocol_sha256": protocol_hash(protocol), "source_protocol_sha256": source_summary["protocol_sha256"],
               "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "runtime": {"python": platform.python_version(), "numpy": np.__version__, "device": "CPU"},
               "cases": results, "common_window_comparisons": common, "samples": samples,
               "interacting_wzw_central_charge_accepted": False}
    _write_json(output / "summary.json", summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for result in results:
        with np.load(result["raw"]) as raw:
            z, groups, tt, old = raw["z"], raw["groups"], raw["connected_tt"], raw["gradient_first_tt"]
        for ax, data in zip(axes, (tt, old)):
            values = 2*z**4*data
            means = [values[groups[:, 0] == ir].mean().real for ir in range(len(protocol["separations"]))]
            ax.plot(protocol["separations"], means, "o-", label=result["case"])
            ax.set(xlabel="physical separation r", ylabel="Re mean[2 z⁴ ⟨TT⟩ connected]")
            ax.grid(alpha=.2)
            ax.legend()
    axes[0].set_title("True FEM metric stress: square then smear")
    axes[1].set_title("Alternative composite: smear derivative then square")
    fig.savefig(output / "metric_stress_comparison.png", dpi=170)
    fig.savefig(output / "metric_stress_comparison.pdf")
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)


if __name__ == "__main__":
    main()
