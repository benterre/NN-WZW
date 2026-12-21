"""Reproducible CPU-first experiments for the direct NN WZW regulator.

All plotted Monte Carlo curves come from stored matrix-field samples. Known
central charges, modular matrices, and Wakimoto outputs are never imported.
The study is a regulator audit, not a certificate of a continuum duality.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from nn_wzw_direct import (DirectWZW, compact_group, device_tensor, group_exp,
                           noncompact_diagnostics, sample, sl2r_iwasawa)
from direct_wzw_surfaces import (flat_torus, sphere, plane_patch,
                                 connected_sum_genus, remove_faces)
from direct_wzw_statistics import (reweight, autocorrelation_ess, split_rhat,
                                   fit_central_charge, central_charge_closure)


def json_ready(value):
    """Strict JSON; unresolved/nonfinite estimates become null, never NaN."""
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, complex):
        return {"real": json_ready(value.real), "imag": json_ready(value.imag)}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_ready(value), indent=2, allow_nan=False)
                          + "\n", encoding="utf-8")


def _covariance(replicas):
    packed = np.concatenate((replicas.real, replicas.imag), axis=-1)
    delta = packed - packed.mean(axis=0)
    return (len(delta) - 1) / len(delta) * delta.T @ delta


def _torus_observables(raw, surface):
    """Unreweighted translational moments in the common flat torus frame."""
    if surface.metadata.get("construction") != "flat_torus":
        raise ValueError("A flat torus and its global frame metadata are required.")
    n = surface.metadata["n"]
    length = surface.metadata["length"]
    alpha = np.asarray(surface.metadata["frame_angles"])
    stress = raw["stress"] * np.exp(-2j * alpha)[None, None, :]
    current = raw["current"] * np.exp(-1j * alpha)[None, None, :, None, None]
    # The first face in each square has the same translated footprint.
    stress = stress[..., ::2]
    current = current[..., ::2, :, :]
    offsets = [(1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (2, 2)]
    offsets = [(a, b) for a, b in offsets if a <= n // 2 and b <= n // 2]
    ij = np.arange(n * n).reshape(n, n)
    moments, field_pairs, current_pairs, distances = [], [], [], []
    for di, dj in offsets:
        shifted = np.roll(np.roll(ij, -di, axis=1), -dj, axis=0).ravel()
        right = stress[..., shifted]
        moments.append(np.stack(((stress * right).mean(axis=-1),
                                  stress.mean(axis=-1), right.mean(axis=-1)), axis=-1))
        g = raw["field"]
        field_pairs.append(np.einsum("...vij,...vij->...v", g.conj(),
                                    g[..., shifted, :, :]).mean(axis=-1) / g.shape[-1])
        current_pairs.append(np.einsum("...vij,...vji->...v", current,
                                       current[..., shifted, :, :]).mean(axis=-1))
        distances.append(length * (di + 1j * dj) / n)
    return {"moments": np.stack(moments, axis=2),
            "field": np.stack(field_pairs, axis=-1),
            "current": np.stack(current_pairs, axis=-1),
            "separations": np.asarray(distances), "offsets": offsets}


def torus_measurements(raw, surface, block_size):
    """Translation average in one global flat frame, then phase reweight.

    Only one orientation of triangles is used, so each insertion has the same
    local averaging footprint. Different displacements retain full covariance.
    The connected subtraction is performed again inside every jackknife block.
    """
    observables = _torus_observables(raw, surface)
    ratio = reweight(observables["moments"], raw["phase"], block_size)
    values, replicas = ratio["estimate"], ratio["jackknife_replicas"]
    ratio["one_point_left"] = values[:, 1].copy()
    ratio["one_point_right"] = values[:, 2].copy()
    ratio["uncentered_pair"] = values[:, 0].copy()
    ratio["estimate"] = values[:, 0] - values[:, 1] * values[:, 2]
    ratio["jackknife_replicas"] = replicas[..., 0] - replicas[..., 1] * replicas[..., 2]
    ratio["covariance"] = _covariance(ratio["jackknife_replicas"])
    return {"tt": ratio, "separations": observables["separations"],
            "field": reweight(observables["field"], raw["phase"], block_size),
            "current": reweight(observables["current"], raw["phase"], block_size),
            "offsets": observables["offsets"]}


def sampling_diagnostics(raw, surface=None):
    """Mixing controls include both components of each measured ratio input.

    Phase-weighted pair numerators can mix more slowly than the action or a
    spatially averaged one-point tensor. Constant traces are listed separately;
    an entirely frozen ensemble cannot pass the diagnostics.
    """
    traces = {"kinetic": raw["kinetic"], "gamma": raw["gamma"]}

    def add_complex(name, values):
        values = np.asarray(values).reshape(*raw["phase"].shape, -1)
        for index in range(values.shape[-1]):
            traces[f"{name}_{index}_real"] = values[..., index].real
            traces[f"{name}_{index}_imaginary"] = values[..., index].imag

    add_complex("phase", raw["phase"])
    add_complex("field_trace", np.trace(raw["field"], axis1=-2, axis2=-1))
    stress = raw["stress"]
    if surface is not None and surface.metadata.get("construction") == "flat_torus":
        stress = stress * np.exp(-2j * np.asarray(surface.metadata["frame_angles"]))
        observed = _torus_observables(raw, surface)
        for name in ("moments", "field", "current"):
            values = observed[name].reshape(*raw["phase"].shape, -1)
            add_complex("torus_" + name, values)
            add_complex("weighted_torus_" + name, values * raw["phase"][..., None])
    add_complex("stress", stress)
    result, constant = {}, []
    for name, trace in traces.items():
        if np.var(trace) < 1e-26:
            constant.append(name)
            continue
        result[name] = dict(autocorrelation_ess(trace), split_rhat=split_rhat(trace))
    checked = list(result.values())
    ess_values = [item["ess"] for item in checked]
    rhat_values = [item["split_rhat"] for item in checked]
    result["minimum_ess"] = (min(ess_values) if ess_values and np.all(np.isfinite(ess_values)) else 0.0)
    result["maximum_split_rhat"] = (max(rhat_values) if rhat_values and np.all(np.isfinite(rhat_values))
                                       else float("inf"))
    result["maximum_tau_int"] = max((item["tau_int"] for item in checked), default=float("inf"))
    result["constant_traces_skipped"] = constant
    result["nonconstant_trace_count"] = len(checked)
    return result


def _block_size(samples):
    candidates = [d for d in range(1, samples + 1) if samples % d == 0 and samples // d >= 4]
    if not candidates:
        raise ValueError("at least four samples per chain required")
    return max(candidates)


def summarize_sample(raw, surface):
    diagnostics = sampling_diagnostics(raw, surface)
    block = _block_size(raw["phase"].shape[1])
    phase_result = reweight(raw["kinetic"], raw["phase"], block)
    summary = {"metadata": raw["metadata"], "acceptance": raw["acceptance"],
               "final_step": raw["final_step"], "diagnostics": diagnostics,
               "phase_mean": phase_result["phase_mean"],
               "phase_error": phase_result["phase_error"],
               "phase_snr": phase_result["phase_snr"],
               "block_size": block, "bare_tensor_only": True,
               "central_charge_validated": False, "duality_validated": False,
               "blocking_length_resolved": block >= 2 * diagnostics["maximum_tau_int"]}
    if surface.metadata.get("construction") == "flat_torus":
        observed = torus_measurements(raw, surface, block)
        fit = fit_central_charge(observed["tt"], observed["separations"],
                                 sampling_diagnostics=diagnostics)
        # A second fit exposes the subleading torus OPE and constant term.
        nuisance = fit_central_charge(observed["tt"], observed["separations"],
                                      include_subleading=True, include_intercept=True,
                                      sampling_diagnostics=diagnostics)
        for value in (fit, nuisance):
            if not summary["blocking_length_resolved"]:
                value["valid"] = False
                value["invalid_reasons"].append("block_length_below_two_autocorrelation_times")
        # Repeat with smaller blocks without reporting that as independent data.
        smaller = max(1, block // 2)
        if raw["phase"].shape[1] % smaller == 0:
            small_obs = torus_measurements(raw, surface, smaller)
            small_fit = fit_central_charge(small_obs["tt"], small_obs["separations"],
                                           sampling_diagnostics=diagnostics)
            if smaller < 2 * diagnostics["maximum_tau_int"]:
                small_fit["valid"] = False
                small_fit["invalid_reasons"].append("block_length_below_two_autocorrelation_times")
            small_fit["block_size"] = smaller
            summary["smaller_block_fit"] = small_fit
        summary.update(measurements=observed, quartic_fit=fit, torus_nuisance_fit=nuisance)
    else:
        # Frame-invariant field correlator exists on every triangulated surface.
        g = raw["field"]
        all_edges = np.concatenate([surface.faces[:, [0, 1]], surface.faces[:, [1, 2]],
                                    surface.faces[:, [2, 0]]])
        pairs = np.unique(np.sort(all_edges, axis=1), axis=0)
        summary["edge_pairs"] = pairs
        obs = np.einsum("...eij,...eij->...e", g[..., pairs[:, 0], :, :].conj(),
                        g[..., pairs[:, 1], :, :]).mean(axis=-1) / g.shape[-1]
        summary["edge_field_correlator"] = reweight(obs, raw["phase"], block)
        summary["central_charge_status"] = "No global flat coordinate or verified curved-space tensor prescription."
    return summary


def _su2_log(g):
    cosine = np.clip(np.trace(g, axis1=-2, axis2=-1).real / 2, -1, 1)
    angle = np.arccos(cosine)
    scale = np.ones_like(angle) * .5
    mask = angle > 1e-7
    scale[mask] = angle[mask] / (2 * np.sin(angle[mask]))
    return scale[..., None, None] * (g - np.swapaxes(g.conj(), -1, -2))


def structural_experiments(device="cpu"):
    """Representation, quadrature and finite-resolution symmetry controls."""
    group = compact_group("SU", 2)
    surf = flat_torus(4)
    rng = np.random.default_rng(14503)
    values = rng.normal(scale=.4, size=(len(surf.vertices), 3))
    basis_rows = []
    reference = None
    for basis in ("hat", "spectral", "fourier"):
        model = DirectWZW(surf, group, level=2, basis=basis, device=device)
        weights = np.linalg.solve(model.features, values)
        start = time.perf_counter()
        observed = model.evaluate(weights, observables=True)
        elapsed = time.perf_counter() - start
        if reference is None:
            reference = observed
        basis_rows.append({"basis": basis, "seconds": elapsed,
                           "condition_number": float(np.linalg.cond(model.features)),
                           "field_error": float(np.max(abs(observed["field"] - reference["field"]))),
                           "action_error": abs(observed["kinetic"] - reference["kinetic"]),
                           "phase_error": abs(observed["phase"] - reference["phase"]),
                           "measure_error": abs(observed["log_measure"] - reference["log_measure"])})
    quadrature = []
    for order in (1, 2, 4, 8, 16):
        model = DirectWZW(surf, group, level=2, radial_order=order, device=device)
        value = model.evaluate(values)
        quadrature.append({"radial_order": order, "gamma": value["gamma"]})
    symmetry = []
    for n in (4, 6, 8, 12):
        surface = flat_torus(n)
        uv = np.asarray(surface.metadata["uv"])
        weights = .55 * np.column_stack((np.sin(2*np.pi*uv[:, 0]),
                                         np.cos(2*np.pi*uv[:, 1]),
                                         np.sin(2*np.pi*(uv[:, 0]+uv[:, 1]))))
        model = DirectWZW(surface, group, level=2, radial_order=8, device=device)
        g = model.node_field(weights).cpu().numpy()
        h = group_exp(device_tensor(.7 * group.generators[0], device,
                                    complex_=True)).cpu().numpy()
        transformed_log = _su2_log(h @ g)
        transformed = -2*np.einsum("aij,vji->va", group.generators, transformed_log).real
        before, after = model.evaluate(weights), model.evaluate(transformed)
        symmetry.append({"n": n, "kinetic_difference": abs(before["kinetic"]-after["kinetic"]),
                         "phase_difference": abs(before["phase"]-after["phase"]),
                         "node_matrix_error": float(np.max(abs(model.node_field(transformed).cpu().numpy()-h@g)))})
    # Iwasawa provides a matrix in SL2R but erases cover lift theta->theta+2pi.
    matrix = sl2r_iwasawa(.4, .7, -.3)
    return {"basis_equivalence": basis_rows, "wz_quadrature": quadrature,
            "global_left_symmetry": symmetry,
            "iwasawa_determinant_error": abs(float(np.linalg.det(matrix))-1),
            "iwasawa_cover_lift_erased": bool(np.allclose(matrix, sl2r_iwasawa(.4+2*np.pi,.7,-.3))),
            "continuum_equivalence_proven": False}


def _configuration_list(command):
    if command == "smoke":
        return [("SU", 2, 2, flat_torus(4), False)]
    # Three independent child/parent triples; no analytic central charges.
    groups = [("SU", 2, 1), ("SU", 2, 2), ("SU", 2, 3), ("SU", 3, 2),
              ("SU", 6, 1), ("SU", 2, 4), ("SU", 4, 2), ("SU", 8, 1),
              ("SU", 3, 3), ("SU", 9, 1), ("SO", 5, 2), ("SO", 6, 2),
              ("SP", 1, 2), ("SP", 2, 1), ("SP", 2, 2)]
    configs = [(family, size, level, flat_torus(4), False) for family, size, level in groups]
    configs.extend([("SU", 2, 2, sphere(1), False),
                    ("SU", 2, 2, plane_patch(4), True)])
    for genus in (2, 3, 4):
        configs.append(("SU", 2, 2, connected_sum_genus(genus, 4), False))
    genus_two = connected_sum_genus(2, 4)
    configs.append(("SU", 2, 2, remove_faces(genus_two, [4]), True))
    # Select a second disjoint face so the two holes are distinct boundaries.
    first_vertices = set(genus_two.faces[4])
    second = next(i for i, face in enumerate(genus_two.faces) if not first_vertices.intersection(face))
    configs.append(("SU", 2, 2, remove_faces(genus_two, [4, second]), True))
    return configs


def _embedding_tests(results):
    index = {(row["metadata"]["group"], row["metadata"]["level"]): row
             for row in results if "quartic_fit" in row}
    tests = []
    for n, k in ((2, 3), (2, 4), (3, 3)):
        keys = [(f"SU({n})", k), (f"SU({k})", n), (f"SU({n*k})", 1)]
        if not all(key in index for key in keys):
            continue
        fit = [index[key]["quartic_fit"] for key in keys]
        # A self-pair would reuse the same samples and is not independent.
        if n == k:
            tests.append({"N": n, "K": k, "status": "not_tested",
                          "reason": "A second independent child ensemble is required.",
                          "duality_validated": False})
            continue
        if not all(item["valid"] and item["central_charge_validated"] for item in fit):
            tests.append({"N": n, "K": k, "status": "not_validated",
                          "reason": "Input stress tensors or correlator fits fail required gates.",
                          "sampled_bare_c": [item["c_estimate"] for item in fit],
                          "duality_validated": False})
            continue
        closure = central_charge_closure(*[value for item in fit
                                           for value in (item["c_estimate"], item["c_error"])])
        tests.append(dict(N=n, K=k, **closure))
    return tests


def make_figures(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "text.usetex": False,
                         "font.size": 10, "figure.dpi": 130})
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    structural = summary["structural"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    rows = structural["global_left_symmetry"]
    axes[0].loglog([r["n"] for r in rows], [r["kinetic_difference"] for r in rows], 'o-', label="kinetic action")
    axes[0].loglog([r["n"] for r in rows], [max(1e-16,r["phase_difference"]) for r in rows], 's-', label="WZ phase")
    axes[0].set(xlabel="torus grid n", ylabel="change under global left multiplication", title="Finite-regulator symmetry defect")
    axes[0].legend(fontsize=8)
    rows = structural["wz_quadrature"]
    axes[1].semilogy([r["radial_order"] for r in rows[:-1]], [max(1e-17, abs(r["gamma"]-rows[-1]["gamma"])) for r in rows[:-1]], 'o-')
    axes[1].set(xlabel="radial quadrature order", ylabel="difference from order 16", title="WZ integral for one NN field")
    diag = summary["noncompact"]
    axes[2].plot(diag["amplitudes"], diag["kinetic_action"], 'o-')
    axes[2].set(xlabel="SL(2,R) field amplitude", ylabel="real action", title="Unbounded direction, WZ phase = 1")
    fig.savefig(figures / "construction_checks.png")
    fig.savefig(figures / "construction_checks.pdf")
    plt.close(fig)
    results = summary["runs"]
    if not results:
        return
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    labels = [f"{r['metadata']['group']} k={r['metadata']['level']}\n{r['metadata']['surface']}" for r in results]
    pos = np.arange(len(results))
    axes[0].errorbar(pos, [abs(r["phase_mean"]) for r in results], yerr=[r["phase_error"] for r in results], fmt='o', capsize=2)
    axes[0].set(ylabel="magnitude of mean WZ phase", title="Pilot ensembles: phase and chain diagnostics")
    axes[0].set_xticks(pos, labels, rotation=75, ha='right', fontsize=7)
    axes[1].plot(pos, [r["diagnostics"]["maximum_split_rhat"] for r in results], 'o')
    axes[1].axhline(1.05, color='C3', linestyle='--', label="declared R-hat gate")
    axes[1].set(ylabel="maximum split R-hat")
    axes[1].set_xticks(pos, labels, rotation=75, ha='right', fontsize=7)
    axes[1].legend()
    fig.savefig(figures / "sampling_diagnostics.png")
    fig.savefig(figures / "sampling_diagnostics.pdf")
    plt.close(fig)
    fitted = [row for row in results if "quartic_fit" in row]
    if fitted:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for row in fitted[:4]:
            obs = row["measurements"]
            z, tt = obs["separations"], obs["tt"]["estimate"]
            values = 2 * z**4 * tt
            axes[0].plot(abs(z), values.real, 'o', label=f"{row['metadata']['group']}, k={row['metadata']['level']}")
        axes[0].set(xlabel="separation on unit torus", ylabel="Re[2 z⁴ ⟨TT⟩ connected]", title="Measured bare tensor; no Ward normalization")
        axes[0].legend(fontsize=8)
        x = np.arange(len(fitted))
        axes[1].errorbar(x, [row["quartic_fit"]["c_estimate"] for row in fitted],
                         yerr=[row["quartic_fit"]["c_error"] for row in fitted], fmt='o', capsize=2)
        axes[1].set_xticks(x, [f"{row['metadata']['group']}\nk={row['metadata']['level']}" for row in fitted], rotation=60, ha='right', fontsize=7)
        axes[1].set(ylabel="bare quartic-fit coefficient", title="Rejected as central-charge measurements")
        fig.savefig(figures / "bare_tt_fits.png")
        fig.savefig(figures / "bare_tt_fits.pdf")
        plt.close(fig)


def run_experiments(command="smoke", output="output/direct_wzw", device="cpu",
                    samples=128, burn=128, thin=4, chains=4, seed=20260909,
                    family="SU", size=2, level=2, surface="torus", resolution=4,
                    genus=2, basis="hat", width=None, measure="haar"):
    if samples < 8 or chains < 2:
        raise ValueError("research diagnostics require >=8 samples and >=2 chains")
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    source_names = ("nn_wzw_direct.py", "direct_wzw_surfaces.py", "direct_wzw_statistics.py",
                    "direct_wzw_experiments.py")
    summary = {"status": "finite_regulator_pilot; continuum_WZW_not_established",
               "command": command, "seed": seed, "device": device,
               "versions": {"python": platform.python_version(), "numpy": np.__version__,
                            "torch": torch.__version__},
               "source_sha256": {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                  for name in source_names},
               "structural": structural_experiments(device),
               "noncompact": noncompact_diagnostics(flat_torus(4)), "runs": []}
    if command == "sample":
        if surface == "torus":
            selected_surface = flat_torus(resolution)
        elif surface == "sphere":
            selected_surface = sphere(resolution)
        elif surface == "plane":
            selected_surface = plane_patch(resolution)
        elif surface == "genus":
            selected_surface = connected_sum_genus(genus, resolution)
        else:
            raise ValueError("sample surface must be torus, sphere, plane, or genus")
        configs = [(family, size, level, selected_surface, surface == "plane")]
    else:
        configs = [] if command == "noncompact" else _configuration_list(command)
    for index, (family, size, level, surface, boundary) in enumerate(configs):
        model = DirectWZW(surface, compact_group(family, size), level=level,
                          identity_boundary=boundary, device=device,
                          basis=basis if command == "sample" else "hat",
                          width=width if command == "sample" else None,
                          measure=measure if command == "sample" else "haar")
        label = f"{index:02d}_{family}{size}_k{level}_{surface.name}"
        print(f"{index+1}/{len(configs)} {label}: sampling {chains} CPU/device chains", flush=True)
        raw = sample(model, samples=samples, burn=burn, thin=thin, chains=chains,
                     seed=seed+1009*index, retain_weights=True, progress=lambda done, total:
                     print(f"  chain {done}/{total} done", flush=True))
        raw["metadata"] = dict(raw["metadata"], surface_metadata=surface.metadata,
                               source_sha256=summary["source_sha256"],
                               runtime_versions=summary["versions"], retained_nn_weights=True)
        np.savez_compressed(out / f"{label}.npz", **{key:value for key,value in raw.items() if key != "metadata"},
                            surface_vertices=surface.vertices, surface_faces=surface.faces,
                            surface_face_coords=surface.face_coords, nn_features=model.features,
                            matrix_generators=model.group.generators,
                            metadata_json=np.asarray(json.dumps(json_ready(raw["metadata"]))))
        row = summarize_sample(raw, surface)
        row["raw_file"] = f"{label}.npz"
        summary["runs"].append(row)
        write_json(out / "summary.json", summary)
    summary["level_rank_tests"] = _embedding_tests(summary["runs"])
    summary["elapsed_seconds"] = time.perf_counter()-started
    summary["all_continuum_gates_passed"] = False
    summary["manuscript_release"] = "withheld: continuum, Ward, global-sector and noncompact gates remain open"
    make_figures(summary, out)
    write_json(out / "summary.json", summary)
    print(f"Saved audited pilot data to {out}; no central charge or duality certified.", flush=True)
    return summary
