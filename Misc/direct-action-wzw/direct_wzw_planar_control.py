"""Direct Gaussian tangent-network control on a Dirichlet planar regulator.

This is the quadratic large-level limit, not an interacting compact WZW
ensemble.  Every covariance is obtained from the regulated action.  No exact
CFT correlator, central charge, level shift or Wakimoto observable is imported.

Write u^a(x)=sum_i theta_i^a phi_i(x), with interior piecewise-linear nodal
features phi_i.  For S=k/(4*pi) sum_a theta_a.T K_D theta_a the normalized
coefficient measure is Gaussian with C=(2*pi/k) inverse(K_D).  The continuum stress coefficient from metric variation is -k.  The operator
here first smears the derivative and then squares it. It is a separate
shrinking-footprint composite, not the exact finite-FEM metric response.
See direct_wzw_metric_control.py for the latter. Wick's identity
therefore gives <TT>_conn=2*k*k*d*(D_z C D_z.T)^2, with d the actual number
of independent coordinate networks, not a supplied central charge.

The reported pole coefficient is fitted after evaluating this covariance.
It is a diagnostic observable, not an accepted continuum central charge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

from direct_wzw_surfaces import Surface, plane_patch


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(_jsonable(data), indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def default_protocol() -> dict:
    """Selection and acceptance rules fixed before numerical comparison."""
    return {
        "schema": 1,
        "model": "direct Gaussian tangent networks; not compact interacting WZW",
        "action": "k/(4*pi) sum_a theta_a.T K_D theta_a",
        "level": 40.0, "coordinate_networks": 3,
        "cases": [[12, 8.0], [24, 8.0], [36, 8.0], [36, 12.0], [48, 16.0]],
        "separations": [0.75, 1.0, 1.5],
        "angles": [0.0, float(np.pi / 4), float(np.pi / 2), float(3 * np.pi / 4)],
        "centres": [[0.0, 0.0], [-0.25, -0.25], [0.25, -0.25],
                    [-0.25, 0.25], [0.25, 0.25]],
        "derivative": "FE two-face cell average, bilinear interpolation of cell centres, D=(Dx-iDy)/2",
        "stress": "T=-k sum_a (smeared D u_a)^2; coefficient from continuum metric response, separate finite-cutoff composite",
        "fit": "complex least-squares A in TT=A/(2*z^4), unweighted all prescribed pairs",
        "checks": {"minimum_separation_over_h": 4.0,
                   "minimum_boundary_distance_over_separation": 2.0,
                   "max_spin4_relative_spread": 0.1,
                   "max_pole_relative_residual": 0.1,
                   "max_same_volume_refinement_relative_change": 0.05,
                   "max_same_spacing_volume_relative_change": 0.05},
        "sample_case": [12, 8.0], "sample_count_per_seed": 8192,
        "sample_seeds": [71837, 99103], "sample_batch_size": 256,
        "negative_controls": ["omit factor 1/2: normalization sensitivity only, not rejected by shape gates", "use Dx only, omit holomorphic derivative"],
        "benchmark_values_used_in_estimation": False,
        "acceptance_scope": "regulator pole diagnostic only; no interacting-WZW acceptance",
    }


def protocol_hash(protocol: dict) -> str:
    return hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def interior_indices(surface: Surface) -> np.ndarray:
    if surface.metadata.get("construction") != "plane_patch":
        raise ValueError("a plane_patch regulator is required")
    n = int(surface.metadata["n"])
    if n < 2:
        raise ValueError("at least one interior vertex is required")
    return np.array([j * (n + 1) + i for j in range(1, n) for i in range(1, n)])


def dirichlet_covariance(surface: Surface, level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return interior ids, stiffness, and the Gaussian coefficient covariance."""
    if not np.isfinite(level) or level <= 0:
        raise ValueError("positive finite level required")
    interior = interior_indices(surface)
    stiffness = surface.stiffness[np.ix_(interior, interior)]
    covariance = (2 * np.pi / level) * np.linalg.solve(stiffness, np.eye(len(interior)))
    covariance = (covariance + covariance.T) / 2
    return interior, stiffness, covariance


def cell_gradient_operators(surface: Surface) -> np.ndarray:
    """Global-frame gradients averaged over the two triangles of each cell.

    These integrate the constant finite-element derivative over equal-area
    triangles.  Rotating the local orthonormal frame is essential.
    """
    interior = interior_indices(surface)
    n = int(surface.metadata["n"])
    inverse = np.full(len(surface.vertices), -1, dtype=int)
    inverse[interior] = np.arange(len(interior))
    alpha = np.asarray(surface.metadata["frame_angles"])
    ca, sa = np.cos(alpha), np.sin(alpha)
    local = surface.gradients
    global_grad = np.stack((ca[:, None] * local[:, :, 0] - sa[:, None] * local[:, :, 1],
                           sa[:, None] * local[:, :, 0] + ca[:, None] * local[:, :, 1]), axis=2)
    out = np.zeros((n * n, 2, len(interior)))
    for f, face in enumerate(surface.faces):
        for a, vertex in enumerate(face):
            index = inverse[vertex]
            if index >= 0:
                out[f // 2, :, index] += global_grad[f, a] / 2
    return out


def point_gradient_operators(surface: Surface, points: np.ndarray) -> np.ndarray:
    """Interpolate cell-average derivatives at fixed physical probe positions.

    The observable has a shrinking O(h) footprint.  It is not a pointwise
    continuum operator at finite h.  Probe locations do not drift on refinement.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("finite points with shape (P,2) required")
    n, length = int(surface.metadata["n"]), float(surface.metadata["length"])
    h = length / n
    q = (points + length / 2) / h - 0.5
    lower = np.floor(q).astype(int)
    if np.any(lower < 0) or np.any(lower + 1 >= n):
        raise ValueError("probes require a full cell-centre interpolation footprint")
    fraction = q - lower
    cells = cell_gradient_operators(surface)
    out = np.zeros((len(points), 2, cells.shape[-1]))
    for dx in (0, 1):
        for dy in (0, 1):
            weight = ((fraction[:, 0] if dx else 1 - fraction[:, 0])
                      * (fraction[:, 1] if dy else 1 - fraction[:, 1]))
            ids = (lower[:, 1] + dy) * n + lower[:, 0] + dx
            out += weight[:, None, None] * cells[ids]
    return out


def probe_pairs(protocol: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    points, z, groups, centres = [], [], [], []
    for ir, r in enumerate(protocol["separations"]):
        for ia, angle in enumerate(protocol["angles"]):
            delta = r * np.array([np.cos(angle), np.sin(angle)])
            for centre in protocol["centres"]:
                centre = np.asarray(centre)
                points.extend([centre - delta / 2, centre + delta / 2])
                z.append(complex(*delta))
                groups.append((ir, ia))
                centres.append(centre)
    return np.asarray(points), np.asarray(z), np.asarray(groups), np.asarray(centres)


def pole_fit(z: np.ndarray, connected_tt: np.ndarray) -> dict:
    """Unweighted complex fit; no expected coefficient or prior is supplied."""
    basis = 1 / (2 * np.asarray(z)**4)
    values = np.asarray(connected_tt)
    coefficient = np.vdot(basis, values) / np.vdot(basis, basis)
    residual = np.linalg.norm(values - coefficient * basis) / max(np.linalg.norm(values), 1e-300)
    return {"coefficient": coefficient, "relative_residual": float(residual)}


def analytic_case(n: int, length: float, protocol: dict, output: Path) -> dict:
    start = time.perf_counter()
    surface = plane_patch(n, length)
    level, dim = float(protocol["level"]), int(protocol["coordinate_networks"])
    interior, stiffness, covariance = dirichlet_covariance(surface, level)
    points, z, groups, centres = probe_pairs(protocol)
    derivative_xy = point_gradient_operators(surface, points)
    derivative = (derivative_xy[:, 0] - 1j * derivative_xy[:, 1]) / 2
    current_covariance = derivative @ covariance @ derivative.T
    ids = np.arange(len(z))
    pair_current = current_covariance[2 * ids, 2 * ids + 1]
    connected_tt = 2 * level**2 * dim * pair_current**2
    # x-only is an intentionally different operator.  Its angular failure is
    # expected from the definition, without consulting a central-charge value.
    x_cov = derivative_xy[:, 0] @ covariance @ derivative_xy[:, 0].T
    x_tt = 2 * level**2 * dim * x_cov[2 * ids, 2 * ids + 1]**2
    h = length / n
    boundary = np.minimum(length / 2 - np.abs(points[::2]),
                          length / 2 - np.abs(points[1::2])).min(axis=1)
    local_coefficients = 2 * z**4 * connected_tt
    current_coefficients = -2 * level * z**2 * pair_current
    margins = {"separation_over_h": np.abs(z) / h,
               "boundary_distance_over_separation": boundary / np.abs(z)}
    fit = pole_fit(z, connected_tt)
    angular = []
    for ir, r in enumerate(protocol["separations"]):
        means = np.array([local_coefficients[np.all(groups == (ir, ia), axis=1)].mean()
                          for ia in range(len(protocol["angles"]))])
        angular.append({"separation": r, "angle_coefficients": means,
                        "mean": means.mean(),
                        "relative_spread": float(np.max(np.abs(means - means.mean()))
                                                 / max(abs(means.mean()), 1e-300))})
    checks = protocol["checks"]
    eligible = ((margins["separation_over_h"] >= checks["minimum_separation_over_h"])
                & (margins["boundary_distance_over_separation"] >= checks["minimum_boundary_distance_over_separation"]))
    output.mkdir(parents=True, exist_ok=True)
    name = f"n{n}_L{length:g}"
    np.savez_compressed(output / f"{name}.npz", interior=interior, stiffness=stiffness,
                        coefficient_covariance=covariance, points=points, z=z, groups=groups,
                        centres=centres, derivative_xy=derivative_xy,
                        current_covariance=current_covariance, pair_current=pair_current,
                        connected_tt=connected_tt, local_coefficients=local_coefficients,
                        current_coefficients=current_coefficients, x_only_tt=x_tt,
                        eligible=eligible, **margins)
    result = {"case": name, "n": n, "length": length, "h": h,
              "interior_width": len(interior), "fit_all_prescribed_pairs": fit,
              "fit_prescribed_geometric_window": pole_fit(z[eligible], connected_tt[eligible]) if eligible.any() else None,
              "geometrically_eligible_pairs": int(eligible.sum()), "total_pairs": len(z),
              "angular": angular,
              "negative_controls": {"missing_half_derivative": pole_fit(z, 16 * connected_tt),
                                    "x_only_derivative": pole_fit(z, x_tt)},
              "minimum_separation_over_h": float(margins["separation_over_h"].min()),
              "minimum_boundary_distance_over_separation": float(margins["boundary_distance_over_separation"].min()),
              "linear_solve_residual": float(np.linalg.norm(stiffness @ covariance - 2 * np.pi / level * np.eye(len(interior)))
                                             / np.sqrt(len(interior))),
              "covariance_symmetry_residual": float(np.max(np.abs(covariance - covariance.T))),
              "seconds": time.perf_counter() - start, "raw": str(output / f"{name}.npz")}
    return result


def sample_gaussian_case(raw_path: Path, protocol: dict, output: Path) -> list[dict]:
    """Sample actual coefficient networks, independently of the Wick TT route.

    Direct products use unbiased sample covariance; samples are independent.
    Batch errors are descriptive, not a continuum acceptance test.  Analytic
    centering removes known Gaussian one-point functions, while the ordinary
    sample-covariance route is also saved and compared.
    """
    with np.load(raw_path) as data:
        covariance, dxy, z = data["coefficient_covariance"], data["derivative_xy"], data["z"]
        exact_pair, exact_tt = data["pair_current"], data["connected_tt"]
    derivative = (dxy[:, 0] - 1j * dxy[:, 1]) / 2
    level, dim = float(protocol["level"]), int(protocol["coordinate_networks"])
    count, batch = int(protocol["sample_count_per_seed"]), int(protocol["sample_batch_size"])
    if count < 2 * batch or count % batch:
        raise ValueError("sample count must be a multiple of the batch size with at least two batches")
    chol = np.linalg.cholesky(covariance)
    # Associate before multiplying samples: this is precisely the same
    # coefficient network u=L xi, evaluated only at required derivative probes.
    feature_at_probes = derivative @ chol
    one_point_t = -level * dim * np.einsum("pi,pi->p", feature_at_probes, feature_at_probes)
    results = []
    for seed in protocol["sample_seeds"]:
        rng = np.random.default_rng(seed)
        batch_current, batch_tt, stress_samples, current_samples = [], [], [], []
        for _ in range(count // batch):
            # Independent standard Gaussian last-layer network coefficients.
            coefficients = rng.normal(size=(batch, dim, len(covariance)))
            du = coefficients @ feature_at_probes.T
            stress = -level * np.sum(du**2, axis=1)
            current_product = np.mean(du[:, :, ::2] * du[:, :, 1::2], axis=1)
            centred = stress - one_point_t
            batch_current.append(current_product.mean(axis=0))
            batch_tt.append((centred[:, ::2] * centred[:, 1::2]).mean(axis=0))
            stress_samples.append(stress)
            current_samples.append(current_product)
        stress = np.concatenate(stress_samples)
        current_product = np.concatenate(current_samples)
        batch_current, batch_tt = np.asarray(batch_current), np.asarray(batch_tt)
        stress_centre = stress - stress.mean(axis=0)
        unbiased_connected = np.sum(stress_centre[:, ::2] * stress_centre[:, 1::2], axis=0) / (count - 1)
        estimate_current, estimate_tt = batch_current.mean(axis=0), batch_tt.mean(axis=0)
        se_current_real = batch_current.real.std(axis=0, ddof=1) / np.sqrt(len(batch_current))
        se_current_imag = batch_current.imag.std(axis=0, ddof=1) / np.sqrt(len(batch_current))
        se_tt_real = batch_tt.real.std(axis=0, ddof=1) / np.sqrt(len(batch_tt))
        se_tt_imag = batch_tt.imag.std(axis=0, ddof=1) / np.sqrt(len(batch_tt))
        fit = pole_fit(z, estimate_tt)
        batch_coefficients = np.asarray([pole_fit(z, y)["coefficient"] for y in batch_tt])
        coefficient_se = np.array([batch_coefficients.real.std(ddof=1), batch_coefficients.imag.std(ddof=1)]) / np.sqrt(len(batch_coefficients))
        path = output / f"gaussian_samples_seed{seed}.npz"
        np.savez_compressed(path, stress=stress, current_products=current_product,
                            one_point_t=one_point_t, exact_current=exact_pair, exact_tt=exact_tt,
                            z=z, batch_current=batch_current, batch_tt=batch_tt,
                            estimate_current=estimate_current, estimate_tt=estimate_tt,
                            unbiased_connected_tt=unbiased_connected,
                            se_current_real=se_current_real, se_current_imag=se_current_imag,
                            se_tt_real=se_tt_real, se_tt_imag=se_tt_imag,
                            batch_coefficients=batch_coefficients)
        results.append({"seed": seed, "samples": count, "independent_samples": True,
                        "proposal": "exact normalized Gaussian coefficient measure via Cholesky",
                        "fit": fit, "coefficient_standard_error_real_imag": coefficient_se,
                        "exact_regulated_fit": pole_fit(z, exact_tt),
                        "current_rms_discrepancy_over_standard_error": float(np.sqrt(np.mean(np.r_[
                            ((estimate_current.real-exact_pair.real)/se_current_real)**2,
                            ((estimate_current.imag-exact_pair.imag)/se_current_imag)**2]))),
                        "tt_rms_discrepancy_over_standard_error": float(np.sqrt(np.mean(np.r_[
                            ((estimate_tt.real-exact_tt.real)/se_tt_real)**2,
                            ((estimate_tt.imag-exact_tt.imag)/se_tt_imag)**2]))),
                        "raw": str(path)})
    return results


def plot_results(output: Path, results: list[dict], protocol: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for result in results:
        with np.load(result["raw"]) as raw:
            local, current, groups = raw["local_coefficients"], raw["current_coefficients"], raw["groups"]
        means = [local[groups[:, 0] == ir].mean().real for ir in range(len(protocol["separations"]))]
        axes[0].plot(protocol["separations"], means, "o-", label=f"n={result['n']}, L={result['length']:g}")
        ir = 1
        values = [current[np.all(groups == (ir, ia), axis=1)].mean().real for ia in range(len(protocol["angles"]))]
        axes[1].plot(np.asarray(protocol["angles"]) / np.pi, values, "o-", label=f"n={result['n']}, L={result['length']:g}")
    axes[0].set(xlabel="physical separation r", ylabel="Re mean[2 z⁴ ⟨TT⟩ connected]",
                title="Gaussian tangent network: measured pole amplitude")
    axes[1].set(xlabel="angle / π (r=1)", ylabel="Re mean[−2 k z² ⟨∂u ∂u⟩]",
                title="Current angular dependence after spin rotation")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(output / "gaussian_planar_control.png", dpi=170)
    fig.savefig(output / "gaussian_planar_control.pdf")
    plt.close(fig)


def run(output: Path, protocol: dict | None = None) -> dict:
    protocol = default_protocol() if protocol is None else protocol
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("output must be new or empty so evidence is preserved")
    output.mkdir(parents=True, exist_ok=True)
    frozen_hash = protocol_hash(protocol)
    _write_json(output / "protocol.json", {"protocol": protocol, "sha256": frozen_hash})
    results = []
    for n, length in protocol["cases"]:
        result = analytic_case(n, length, protocol, output)
        results.append(result)
        _write_json(output / "analytic_results.json", results)
        print(f"{result['case']}: pole fit {result['fit_all_prescribed_pairs']['coefficient']}; "
              f"residual {result['fit_all_prescribed_pairs']['relative_residual']:.4g}", flush=True)
    sample_n, sample_length = protocol["sample_case"]
    sample_path = output / f"n{sample_n}_L{sample_length:g}.npz"
    samples = sample_gaussian_case(sample_path, protocol, output)
    # Comparisons use all prescribed probes. They diagnose cutoff dependence;
    # geometrically ineligible points cannot promote a result to acceptance.
    changes = []
    for i, first in enumerate(results):
        for second in results[i+1:]:
            same_length = np.isclose(first["length"], second["length"])
            same_h = np.isclose(first["h"], second["h"])
            if same_length or same_h:
                a = first["fit_all_prescribed_pairs"]["coefficient"]
                b = second["fit_all_prescribed_pairs"]["coefficient"]
                with np.load(first["raw"]) as raw_first, np.load(second["raw"]) as raw_second:
                    common = raw_first["eligible"] & raw_second["eligible"]
                    if common.any():
                        first_common = pole_fit(raw_first["z"][common], raw_first["connected_tt"][common])
                        second_common = pole_fit(raw_second["z"][common], raw_second["connected_tt"][common])
                        common_change = float(abs(first_common["coefficient"] - second_common["coefficient"])
                                              / max(abs(second_common["coefficient"]), 1e-300))
                    else:
                        first_common = second_common = common_change = None
                changes.append({"first": first["case"], "second": second["case"],
                                "varied": "UV spacing at fixed volume" if same_length else "IR volume at fixed spacing",
                                "relative_coefficient_change": float(abs(a-b)/max(abs(b), 1e-300)),
                                "common_geometric_window_pairs": int(common.sum()),
                                "first_common_window_fit": first_common,
                                "second_common_window_fit": second_common,
                                "common_window_relative_coefficient_change": common_change})
    summary = {"protocol_sha256": frozen_hash,
               "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "runtime": {"python": platform.python_version(), "numpy": np.__version__, "device": "CPU"},
               "scientific_scope": "Gaussian tangent-limit control; no interacting WZW result",
               "cases": results, "cutoff_comparisons": changes, "independent_samples": samples,
               "continuum_central_charge_accepted": False,
               "reason": "No interacting compact ensemble or continuum stress renormalization is established by a Gaussian control."}
    _write_json(output / "summary.json", summary)
    plot_results(output, results, protocol)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, help="JSON protocol dictionary, frozen and hashed before execution")
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text(encoding="utf-8")) if args.protocol else None
    run(args.output, config)


if __name__ == "__main__":
    main()
