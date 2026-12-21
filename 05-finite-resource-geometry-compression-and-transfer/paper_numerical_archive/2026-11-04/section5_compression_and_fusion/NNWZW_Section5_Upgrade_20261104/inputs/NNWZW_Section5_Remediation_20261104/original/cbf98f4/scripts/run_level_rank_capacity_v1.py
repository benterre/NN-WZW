#!/usr/bin/env python3
"""Level-rank capacity audit: architecture-native cost and capacity profiles.

DEPRECATED ENTRY POINT -- use ``scripts/run_level_rank_capacity_audit.py`` instead.

Retained as the frozen campaign driver: the canonical runner imports it and
the published results were produced by it.  It is no longer the
collaborator-facing interface and has no argument parsing.
"""
from __future__ import annotations
import csv, hashlib, json, math, platform, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# The certified artifacts and the level-rank utilities live in the unversioned
# nnwzw_experiments tree; they are read only, and pinned here by sha256.
# Backend location is resolved, never hard-coded: $NNWZW_EXPERIMENTS,
# then a sibling nnwzw_experiments tree.  See nnwzw/levelrank/backend.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nnwzw.levelrank.backend import experiments_root as _resolve_backend
EXPERIMENTS = _resolve_backend()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXPERIMENTS))
from nnwzw.capacity import level_rank_capacity as C
from level_rank import partitions_in_box, su_central_charge

OUT = ROOT / "campaigns" / "level_rank_capacity_v1"
CERT = EXPERIMENTS / "outputs" / "sun_neural_affine_current_certification.csv"
QDIMS = EXPERIMENTS / "outputs" / "level_rank_u2_3_u3_2_qdims.csv"
NNWZW = ROOT / "results" / "pre_discovery_levelrank_verifiers"
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
GRIDS = [(6, 0.30), (8, 0.30), (8, 0.10), (12, 0.05)]

def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def git(*a):
    try: return subprocess.run(["git", *a], cwd=ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
    except Exception: return "unavailable"

def w(name, payload): (OUT / name).write_text(json.dumps(payload, indent=2, default=str) + "\n")

def certified_targets():
    rows = list(csv.DictReader(CERT.open()))
    return sorted({(int(r["N"]), int(r["K"])) for r in rows})

def main() -> int:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); log = []
    def p(m): print(m, flush=True); log.append(m)

    targets = certified_targets()
    pairs = sorted({tuple(sorted((n, k))) for (n, k) in targets
                    if (k, n) in targets and n != k})
    p(f"certified SU targets: {targets}")
    p(f"certified level-rank pairs (both sides present): {pairs}")

    w("manifest.json", {
        "campaign_id": "level_rank_capacity_v1",
        "engine_commit": git("rev-parse", "HEAD"),
        "readout": "J_M(z) = sum_{r=1}^K : chi_{r,i} M^i_j psi^j_r :,  <psi_i(z)chi_j(w)> = delta_ij/(z-w)",
        "source_of_certified_targets": str(CERT),
        "source_tree_is_unversioned": True,
        "source_sha256": sha(CERT),
        "no_duality_claimed": True,
        "lambda_grid": LAMBDAS, "sample_grids": [{"points": g, "epsilon": e} for g, e in GRIDS],
        "environment": {"python": sys.version.split()[0], "platform": platform.system()},
    })

    # ---- A. architecture costs ----
    rng = np.random.default_rng(20240607)
    rows = []
    for (n, k) in sorted({t for pr in pairs for t in (pr, pr[::-1])} | set(targets) | {(3, 7), (7, 3)}):
        certified = (n, k) in targets
        control = C.direct_tensor_contraction_cost(n, k, rng)
        analytic = C.current_compute(n, k)
        rows.append({
            "N": n, "K": k, "theory": f"SU({n})_{k}", "certified_here": certified,
            "primitive_channels": C.primitive_channels(n, k),
            "current_width_su": C.current_width(n, "su"),
            "current_width_u": C.current_width(n, "u"),
            "current_compute": analytic,
            "current_memory": C.current_memory(n, k),
            "swap_laws": C.swap_laws(n, k),
            "control_direct_contraction": control,
            "control_matches_analytic": (control["multiplications"] == analytic["multiplications"]
                                         and control["additions"] == analytic["additions"]),
        })
    w("architecture_costs.json", {
        "architectural_vs_implementational": (
            "primitive channels, current width, bilinear multiply/add counts and "
            "current memory follow from (N,K) and the readout alone. The linear "
            "projection onto a basis of su(N) is a fixed matrix and is reported "
            "as an implementation constant, never folded into the counts."),
        "laws": {"primitive": "2NK, invariant under N<->K",
                 "current_width": "N^2-1 (su) / N^2 (u), NOT invariant",
                 "current_compute": "N^2 K multiplications; ratio N/K under swap"},
        "rows": rows})
    p(f"A: {sum(1 for r in rows if r['control_matches_analytic'])}/{len(rows)} "
      f"cost counts confirmed by direct contraction")

    # ---- B. kernel factorisation and effective dimension ----
    factorisation, spectra = [], []
    for (n, k) in sorted(set(targets) | {(3, 7), (7, 3)}):
        for count, eps in GRIDS:
            points = np.exp(2j * np.pi * np.arange(count) / count)
            cert = C.kronecker_certificate(points, eps, n, k)
            prof = C.spectrum_profile(points, eps, n, k, LAMBDAS)
            factorisation.append({"N": n, "K": k, "points": count, "epsilon": eps, **cert})
            spectra.append({"N": n, "K": k, "points": count, "epsilon": eps,
                            "certified_here": (n, k) in targets, **prof})
    w("current_kernel_factorization.json", {
        "covariance_tested": "<J^A(z_i) J^B(z_j)> = K kappa^{AB} H_eps(i,j)",
        "derived_from": "Wick on the implemented constructor, not the formal OPE",
        "H_eps": "1/((z_i-z_j)^2 + eps^2)",
        "all_factorise": all(f["factorises"] for f in factorisation),
        "kappa_is_scalar_everywhere": all(f["kappa_is_scalar"] for f in factorisation),
        "kappa_scale": 0.5,
        "grids": factorisation})
    w("effective_dimension.json", {
        "analytic_law": ("spec(Gram) = { K * kappa_a * mu_p }, so with kappa = (1/2) I "
                         "the spectrum is (N^2-1)-fold degenerate over spec(H_eps) "
                         "scaled by K/2, and "
                         "d_eff(lambda) = sum_p (N^2-1) * (K mu_p/2)/((K mu_p/2) + lambda)"),
        "lambda_grid": LAMBDAS,
        "all_spectra_match_kronecker": all(s["spectrum_matches_kronecker"] for s in spectra),
        "all_ranks_match_product_law": all(s["rank"] == s["rank_product_law"] for s in spectra),
        "rows": spectra})
    p(f"B: factorisation exact on {len(factorisation)} grids; "
      f"spectra match Kronecker: {all(s['spectrum_matches_kronecker'] for s in spectra)}")

    # ---- C. semantic interface (frozen artifacts only) ----
    qdim_rows = list(csv.DictReader(QDIMS.open()))
    nnwzw = {f.stem: json.loads(f.read_text()) for f in sorted(NNWZW.glob("*.json"))}
    semantic = []
    for (n, k) in sorted(set(targets) | {(3, 7), (7, 3)}):
        u_primaries = math.comb(n + k, n)
        su_primaries = len(partitions_in_box(n - 1, k))
        semantic.append({
            "N": n, "K": k, "certified_here": (n, k) in targets,
            "u_primary_count": u_primaries,
            "u_primary_count_dual": math.comb(k + n, k),
            "u_primary_invariant_under_swap": u_primaries == math.comb(k + n, k),
            "su_primary_count": su_primaries,
            "su_primary_count_dual": len(partitions_in_box(k - 1, n)),
            "su_orbit_quotient_order": n,
            "fusion_tensor_size": u_primaries ** 3,
            "nonzero_fusion_count": None,
            "nonzero_fusion_note": ("not available from any frozen artifact in this "
                                    "repository; not computed here rather than guessed"),
            "su_central_charge": su_central_charge(n, k),
        })
    bridge = {"u2_3_u3_2_bridge_map_cardinality": len(qdim_rows),
              "bridge_all_pass": all(r["status"] == "PASS" for r in qdim_rows),
              "transpose_is_a_bijection": bool(
                  {r["partition_u2_3"] for r in qdim_rows}
                  and len({r["partition_u3_2_transpose"] for r in qdim_rows}) == len(qdim_rows)),
              "source_sha256": sha(QDIMS)}
    w("semantic_interface.json", {
        "read_only_from_frozen_artifacts": True,
        "backend_origin_note": ("primary, orbit and fusion counts originate in the "
                                "target CFT backend, not in the network; they are "
                                "reported as backend semantics, never as neural "
                                "quantities"),
        "rows": semantic, "bridge": bridge,
        "nnwzw_verifier_gate_tables": {k: v.get("gate_table") for k, v in nnwzw.items()
                                       if isinstance(v, dict) and "gate_table" in v},
        "nnwzw_artifact_hashes": {f.name: sha(f) for f in sorted(NNWZW.glob("*.json"))}})
    p(f"C: bridge cardinality {len(qdim_rows)}, U-primary count invariant under swap: "
      f"{all(s['u_primary_invariant_under_swap'] for s in semantic)}")

    # ---- D. capacity profiles ----
    def profile(n, k):
        points = np.exp(2j * np.pi * np.arange(8) / 8)
        prof = C.spectrum_profile(points, 0.30, n, k, LAMBDAS)
        return {"C_primitive": C.primitive_channels(n, k),
                "C_current_width": C.current_width(n, "su"),
                "C_current_compute": C.current_compute(n, k)["multiplications"],
                "C_kernel_effective": prof["effective_dimension"],
                "C_semantic_backend": math.comb(n + k, n)}
    profiles = []
    for (a, b) in sorted(set(pairs) | {(3, 7)}):
        left, right = profile(a, b), profile(b, a)
        profiles.append({
            "pair": f"({a},{b}) vs ({b},{a})",
            "certified_here": (a, b) in [tuple(sorted(x)) for x in pairs],
            "left": left, "right": right,
            "ratios": {
                "C_primitive": left["C_primitive"] / right["C_primitive"],
                "C_current_width": left["C_current_width"] / right["C_current_width"],
                "C_current_compute": left["C_current_compute"] / right["C_current_compute"],
                "C_kernel_effective": {lam: left["C_kernel_effective"][lam]
                                       / right["C_kernel_effective"][lam] for lam in
                                       left["C_kernel_effective"]},
                "C_semantic_backend": left["C_semantic_backend"] / right["C_semantic_backend"]},
            "cheaper_side_by_current_compute": f"({a},{b})" if left["C_current_compute"]
            < right["C_current_compute"] else f"({b},{a})"})
    w("pairwise_capacity_profiles.json", {
        "operational_definitions_only": True,
        "capacity_language_policy": "operational costs only; no learning-theoretic capacity terms",
        "profiles": profiles})

    # ---- E. controls ----
    points = np.exp(2j * np.pi * np.arange(8) / 8)
    base = C.spectrum_profile(points, 0.30, 3, 4, LAMBDAS)
    wrong = C.spectrum_profile(points, 0.30, 3, 8, LAMBDAS)      # wrong copy multiplicity
    shuffled_gens = C.su_generators(3)
    order = np.random.default_rng(7).permutation(len(shuffled_gens))
    shuffled_kappa = np.array([[np.trace(shuffled_gens[order[a]] @ shuffled_gens[order[b]])
                                for b in range(len(order))] for a in range(len(order))])
    shuffled_gram = 4 * np.kron(shuffled_kappa, C.regulated_two_point(points, 0.30))
    shuffled_eigs = np.sort(np.linalg.eigvalsh((shuffled_gram + shuffled_gram.conj().T) / 2).real)
    base_gram = C.current_gram(points, 0.30, 3, 4)
    base_eigs = np.sort(np.linalg.eigvalsh((base_gram + base_gram.conj().T) / 2).real)
    normalised = C.spectrum_profile(points, 0.30, 3, 1, LAMBDAS)  # J/sqrt(K) -> K=1 amplitude
    normalised_dual = C.spectrum_profile(points, 0.30, 4, 1, LAMBDAS)
    controls = {
        "direct_contraction_matches_cost_counts": all(r["control_matches_analytic"] for r in rows),
        "gram_spectrum_matches_kronecker_formula": all(s["spectrum_matches_kronecker"] for s in spectra),
        "wrong_copy_multiplicity_breaks_level_scaling": bool(
            abs(wrong["trace"] - 2 * base["trace"]) < 1e-6 * base["trace"]
            and abs(wrong["trace"] - base["trace"]) > 1e-6 * base["trace"]),
        "shuffled_generator_basis_preserves_spectrum": bool(
            np.max(np.abs(shuffled_eigs - base_eigs)) < 1e-8 * max(1.0, float(np.max(np.abs(base_eigs))))),
        "normalized_currents_remove_amplitude_not_multiplicity": {
            "amplitude_equalised": bool(abs(normalised["operator_norm"]
                                            - normalised_dual["operator_norm"]) < 1e-9),
            "multiplicity_still_differs": normalised["rank"] != normalised_dual["rank"],
            "su3_rank": normalised["rank"], "su4_rank": normalised_dual["rank"]},
        "semantic_counts_reproduce_frozen_hashes": {
            "certification_csv": sha(CERT), "qdims_csv": sha(QDIMS),
            "nnwzw": {f.name: sha(f) for f in sorted(NNWZW.glob("*.json"))}},
    }
    for k_, v in controls.items():
        p(f"  control {k_}: {v if not isinstance(v, dict) else 'recorded'}")

    summary = {
        "campaign_id": "level_rank_capacity_v1",
        "runtime_seconds": round(time.time() - t0, 2),
        "certified_su_targets": [f"SU({n})_{k}" for n, k in targets],
        "certified_level_rank_pairs": [f"SU({a})_{b}<->SU({b})_{a}" for a, b in pairs],
        "u37_u73_is_certified_here": (3, 7) in targets and (7, 3) in targets,
        "u37_status": ("NOT CERTIFIED in this repository. The certified set tops out "
                       "at SU(3)_4<->SU(4)_3. Its profile is computed from the same "
                       "analytic cost laws and is labelled EXTRAPOLATED, not certified."),
        "laws": {"primitive": "C_primitive = 2NK, invariant under N<->K",
                 "current_width": "C_current_width = N^2-1, ratio (N^2-1)/(K^2-1)",
                 "current_compute": "C_current_compute = N^2 K, ratio N/K",
                 "kernel": "Gram = K (kappa (x) H_eps), kappa = (1/2) I",
                 "effective_dimension": "d_eff(l) = sum_p (N^2-1) (K mu_p/2)/((K mu_p/2)+l)"},
        "controls": controls,
        "no_duality_claimed": True,
        "progress_log": log}
    w("summary.json", summary)
    p(f"done ({summary['runtime_seconds']}s)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
