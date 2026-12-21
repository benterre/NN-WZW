#!/usr/bin/env python3
"""AG5: break the primitive-budget confound with the smallest controlled extension.

AG4 left one binding limitation: within the eight-theory atlas the certified
level-rank pairs were EXACTLY the equal-2NK pairs, so duality could not be
disentangled from equal primitive budget.  AG5 adds only SU(2)_6 and SU(6)_2,
which creates a block of four theories all at 2NK = 24 containing two certified
dual edges and four equal-budget NON-dual controls.

No new metric is introduced: every distance uses the frozen AG4 definitions.
No model is trained.  AG0-AG4 artifacts are read-only; AG5 writes only in ag5/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nnwzw.geometry import architecture as ARCH      # noqa: E402
from nnwzw.geometry import contraction as CON        # noqa: E402
from nnwzw.geometry import semantic as SEM           # noqa: E402
from nnwzw.levelrank import backend as BK            # noqa: E402

AG = ROOT / "campaigns" / "architecture_geometry_v1"
DEFAULT_OUT = AG / "ag5"

# =========================================================================
# AG5.2 -- FROZEN BLOCK MEMBERSHIP.  Declared before any distance is computed.
# =========================================================================
#: the four theories of the fixed primitive-budget block, all with 2NK = 24
B12 = ((2, 6), (6, 2), (3, 4), (4, 3))
#: predeclared certified level-rank edges inside the block
B12_DUAL_EDGES = (((2, 6), (6, 2)), ((3, 4), (4, 3)))
#: the two theories AG5 adds; the other two are already in the frozen atlas
NEW_THEORIES = ((2, 6), (6, 2))
#: expected primitive budget for every member of the block
EXPECTED_BUDGET = 24
#: predeclared screening ranks (N-1), stated in the mission before measurement
EXPECTED_SCREENING_RANK = {(2, 6): 1, (6, 2): 5, (3, 4): 2, (4, 3): 3}
#: AG5.4 tolerance -- the SAME value the frozen AG4 tests already use for
#: "semantic distance vanishes".  Declared here and never tuned afterwards.
SEM_TOLERANCE = 1e-10
#: AG5.7 frozen block from the original atlas: every theory has N+K = 7
NK7_BLOCK = ((2, 5), (5, 2), (3, 4), (4, 3))


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                    # pragma: no cover
        return "unknown"


def is_b12_dual(a, b) -> bool:
    return ((a, b) in B12_DUAL_EDGES) or ((b, a) in B12_DUAL_EDGES)


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# -------------------------------------------------------------------------
# AG5.1 -- verification of the two new theories
# -------------------------------------------------------------------------
def verify_new_theory(n: int, k: int) -> dict:
    rec = SEM.theory_semantic_record(n, k)
    md = rec["md"]
    split = CON.screening_split(n, k)
    phase_dev = max(float(np.max(np.abs(np.abs(SEM.phase_transform(md["S"], s)) ** 2
                                        - md["P"]))) for s in range(5))
    return dict(
        theory=md["theory"], N=n, K=k,
        modular_backend=dict(
            n_primaries=md["n_primaries"],
            s_unitary=rec["checks"]["primary"]["s_unitary"],
            s_symmetric=rec["checks"]["primary"]["s_symmetric"],
            probability_rows_sum_to_one=rec["checks"]["primary"]["rows_sum_to_one"],
            max_row_sum_deviation=rec["checks"]["primary"]["max_row_sum_deviation"],
            nonnegative=rec["checks"]["primary"]["nonnegative"],
            phase_invariant=bool(phase_dev < 1e-12),
            phase_invariance_max_deviation=phase_dev),
        simple_current_orbits=dict(
            Q=md["Q"], orbit_sizes=md["orbit_sizes"], orbits=md["orbits"],
            simple_current_order=md["simple_current_order"],
            has_fixed_point=md["has_fixed_point"],
            action_is_free=not md["has_fixed_point"],
            orbit_rows_sum_to_one=rec["checks"]["orbit"]["rows_sum_to_one"],
            max_orbit_row_deviation=rec["checks"]["orbit"]["max_row_sum_deviation"]),
        quantum_dimensions=rec["qdim"],
        orbit_quantum_dimension=rec["orbit_qdim"],
        semantic_geometry=dict(
            p_orbit=[[float(x) for x in row] for row in rec["p_orbit"]],
            d_intrinsic=[[float(x) for x in row] for row in rec["d_intrinsic"]],
            measure_orbit_size=[float(x) for x in rec["mu_orbit_size"]]),
        screening_geometry=dict(
            rank=split["rank"], denominator=split["denominator"],
            full_spectrum=split["full_spectrum"],
            shape_spectrum=split["shape_spectrum"],
            scale_trace=split["scale_trace"],
            rank_matches_N_minus_1=bool(split["rank"] == n - 1),
            rank_matches_predeclared=bool(
                split["rank"] == EXPECTED_SCREENING_RANK[(n, k)])),
        primitive_channels=2 * n * k)


def verify_new_bridge() -> dict:
    """The transpose bridge for the new pair, from the backend's own machinery."""
    label = "SU(2)_6 <-> SU(6)_2"
    pair = BK.load_pair(label, (2, 6), (6, 2))
    theta = tuple(int(x) for x in pair["theta"])
    intertwines = bool(np.array_equal(
        pair["M_left"], pair["M_right"][np.ix_(theta, theta, theta)]))
    return dict(
        pair=label, Q=pair["Q"], theta=list(theta),
        theta_intertwines_orbit_fusion=intertwines,
        theta_source="backend transpose canonicalisation of the weights",
        theta_inferred_from_semantic_distance=False,
        orbit_sizes_left=pair["orbit_sizes_left"],
        orbit_sizes_right=pair["orbit_sizes_right"],
        simple_current_free_left=pair["simple_current_free_left"],
        simple_current_free_right=pair["simple_current_free_right"],
        max_rounding_residual=pair["max_rounding_residual"],
        local_primaries_left=pair["local_primaries_left"],
        local_primaries_right=pair["local_primaries_right"])


def certify_new_theories() -> dict:
    """Optional: run the frozen generic primary-certification constructor.

    Uses the backend's own ``_certify_theory(N, K)`` with no new assumptions and
    without invoking ``run_experiment``, so no frozen backend CSV is rewritten.
    Reported separately; AG5's claims do not depend on it.
    """
    sys.path.insert(0, str(ROOT.parent))
    import importlib
    m = importlib.import_module(
        "nnwzw_experiments.experiments.run_sun_neural_primary_certification")
    out = {}
    for n, k in NEW_THEORIES:
        _, summary, _ = m._certify_theory(n, k)
        out[ARCH.theory_label(n, k)] = {
            key: summary.get(key) for key in (
                "final_label", "n_weights_tested",
                "n_primary_readouts_implemented", "max_highest_weight_residual",
                "max_current_primary_residual",
                "max_representation_commutator_residual",
                "max_conformal_weight_residual",
                "simple_current_primary_action_status",
                "negative_controls_status")}
    out["frozen_THEORIES_list"] = [list(t) for t in m.THEORIES]
    out["new_theories_in_frozen_list"] = bool(
        set(NEW_THEORIES) & {tuple(t) for t in m.THEORIES})
    out["generic_constructor_used"] = "_certify_theory(N, K)"
    out["new_assumptions_introduced"] = False
    out["frozen_backend_csvs_rewritten"] = False
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--certify", action="store_true",
                    help="also run the generic neural primary certification for "
                         "the two new theories (~4 min; reported separately)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- AG5.2 block verification, before any distance ----
    budgets = {ARCH.theory_label(*t): 2 * t[0] * t[1] for t in B12}
    edges = list(itertools.combinations(B12, 2))
    assert len(edges) == 6
    block = dict(
        block="B12", declared_before_distances=True,
        members=[ARCH.theory_label(*t) for t in B12],
        primitive_budgets=budgets,
        expected_budget=EXPECTED_BUDGET,
        all_equal_expected_budget=bool(
            all(v == EXPECTED_BUDGET for v in budgets.values())),
        n_edges=len(edges),
        predeclared_dual_edges=[f"{ARCH.theory_label(*a)}|{ARCH.theory_label(*b)}"
                                for a, b in B12_DUAL_EDGES],
        predeclared_nondual_controls=[
            f"{ARCH.theory_label(*a)}|{ARCH.theory_label(*b)}"
            for a, b in edges if not is_b12_dual(a, b)],
        semantic_tolerance=SEM_TOLERANCE,
        tolerance_source="the value already used by the frozen AG4 test suite",
        new_theories=[ARCH.theory_label(*t) for t in NEW_THEORIES],
        expected_screening_ranks={ARCH.theory_label(*t): r
                                  for t, r in EXPECTED_SCREENING_RANK.items()})
    block["new_theory_verification"] = {ARCH.theory_label(*t): verify_new_theory(*t)
                                        for t in NEW_THEORIES}
    block["new_bridge"] = verify_new_bridge()
    if args.certify:
        block["neural_primary_certification"] = certify_new_theories()
    else:
        block["neural_primary_certification"] = dict(
            status="NOT_RUN_THIS_INVOCATION",
            note="re-run with --certify; reported separately and not required")
    (out / "equal_budget_block.json").write_text(
        json.dumps(block, indent=2, default=float) + "\n")

    # ---- AG5.3 metrics on the six edges (frozen AG4 definitions only) ----
    recs = {t: SEM.theory_semantic_record(*t) for t in B12}
    splits = {t: CON.screening_split(*t) for t in B12}
    rows = []
    for a, b in edges:
        sem = CON.semantic_pair_distance(recs[a], recs[b])
        scr = CON.screening_pair_split(splits[a], splits[b])
        rows.append(dict(
            theory_a=ARCH.theory_label(*a), theory_b=ARCH.theory_label(*b),
            relation=("certified_level_rank_edge" if is_b12_dual(a, b)
                      else "equal_budget_nondual_control"),
            primitive_budget_a=2 * a[0] * a[1], primitive_budget_b=2 * b[0] * b[1],
            primitive_budget_difference=2 * a[0] * a[1] - 2 * b[0] * b[1],
            SCREENING_FULL=scr["SCREENING_FULL"],
            SCREENING_SHAPE=scr["SCREENING_SHAPE"],
            SCREENING_SCALE=scr["SCREENING_SCALE"],
            screening_rank_a=splits[a]["rank"], screening_rank_b=splits[b]["rank"],
            screening_rank_difference=scr["rank_difference"],
            D_sem_modular=sem["D_sem_modular"],
            Q_a=sem["Q_a"], Q_b=sem["Q_b"],
            equal_sector_count=sem["equal_sector_count"],
            solver_status=sem["solver_status"],
            n_vertices_enumerated=sem["n_vertices_enumerated"],
            interior_beat_vertex=sem["interior_beat_vertex"],
            padding_applied=sem["padding_applied"]))
    write_csv(out / "equal_budget_distances.csv", rows)

    # ---- AG5.4 primary falsifiable test ----
    dual_rows = [r for r in rows if r["relation"] == "certified_level_rank_edge"]
    ctrl_rows = [r for r in rows if r["relation"] != "certified_level_rank_edge"]
    dual_max = max(r["D_sem_modular"] for r in dual_rows)
    ctrl_min = min(r["D_sem_modular"] for r in ctrl_rows)
    delta_budget = ctrl_min - dual_max
    cond1 = all(r["D_sem_modular"] <= SEM_TOLERANCE for r in dual_rows)
    cond2 = all(r["D_sem_modular"] > SEM_TOLERANCE for r in ctrl_rows)
    cond3 = delta_budget > 0
    separation = ("EQUAL_BUDGET_SEPARATION_PASS"
                  if (cond1 and cond2 and cond3)
                  else "EQUAL_BUDGET_SEPARATION_FAIL")

    # ---- AG5.5 local inequivalence on the dual edges ----
    local = []
    for a, b in B12_DUAL_EDGES:
        r = next(x for x in rows
                 if {x["theory_a"], x["theory_b"]}
                 == {ARCH.theory_label(*a), ARCH.theory_label(*b)})
        local.append(dict(
            edge=f"{r['theory_a']}|{r['theory_b']}",
            screening_rank_a=r["screening_rank_a"],
            screening_rank_b=r["screening_rank_b"],
            ranks_match_predeclared=bool(
                r["screening_rank_a"] == EXPECTED_SCREENING_RANK[a]
                and r["screening_rank_b"] == EXPECTED_SCREENING_RANK[b]),
            E_LR_descriptive=r["SCREENING_FULL"],
            D_screening_full=r["SCREENING_FULL"],
            D_screening_shape=r["SCREENING_SHAPE"],
            locally_inequivalent=bool(r["SCREENING_FULL"] > 0),
            semantic_distance=r["D_sem_modular"]))

    budget_sep = dict(
        question=("at fixed primitive budget 2NK = 24, do semantic distances "
                  "vanish only on the certified level-rank edges?"),
        tolerance=SEM_TOLERANCE, tolerance_declared_before_results=True,
        dual_edges=[dict(edge=f"{r['theory_a']}|{r['theory_b']}",
                         D_sem=r["D_sem_modular"],
                         vanishes=bool(r["D_sem_modular"] <= SEM_TOLERANCE))
                    for r in dual_rows],
        nondual_edges=[dict(edge=f"{r['theory_a']}|{r['theory_b']}",
                            D_sem=r["D_sem_modular"],
                            nonzero=bool(r["D_sem_modular"] > SEM_TOLERANCE))
                       for r in ctrl_rows],
        max_dual_D_sem=dual_max, min_nondual_D_sem=ctrl_min,
        Delta_budget=delta_budget,
        condition_1_duals_vanish=bool(cond1),
        condition_2_nonduals_positive=bool(cond2),
        condition_3_Delta_positive=bool(cond3),
        verdict=separation,
        local_inequivalence=local,
        all_dual_edges_locally_separated=bool(
            all(x["locally_inequivalent"] for x in local)),
        note=("dual edges are NOT required to be locally farther apart than "
              "non-dual controls; that is not a prediction of level-rank duality"))
    (out / "budget_separation.json").write_text(
        json.dumps(budget_sep, indent=2, default=float) + "\n")

    # ---- AG5.6 two-axis classification ----
    def classify(local_d, sem_d):
        loc0 = local_d <= SEM_TOLERANCE
        sem0 = sem_d <= SEM_TOLERANCE
        if loc0 and sem0:
            return "reparameterization_like"
        if not loc0 and sem0:
            return "semantically_equivalent_dual_like"
        if not loc0 and not sem0:
            return "ordinarily_distinct"
        return "local_zero_semantic_nonzero_UNEXPECTED"

    two_axis = [dict(
        theory_a=r["theory_a"], theory_b=r["theory_b"], block="B12",
        relation=r["relation"],
        local_screening_distance=r["SCREENING_FULL"],
        semantic_modular_distance=r["D_sem_modular"],
        classification=classify(r["SCREENING_FULL"], r["D_sem_modular"]))
        for r in rows]

    # ---- AG5.7 frozen N+K=7 block, read from AG4 outputs only ----
    ag4 = list(csv.DictReader((AG / "ag4" / "contraction_atlas.csv").open()))
    nk7_labels = {ARCH.theory_label(*t) for t in NK7_BLOCK}
    nk7 = [r for r in ag4
           if r["theory_a"] in nk7_labels and r["theory_b"] in nk7_labels]
    nk7_rows = [dict(
        theory_a=r["theory_a"], theory_b=r["theory_b"], block="N+K=7",
        relation=r["relation"],
        local_screening_distance=float(r["SCREENING_FULL"]),
        semantic_modular_distance=float(r["D_sem_modular"]),
        classification=classify(float(r["SCREENING_FULL"]),
                                float(r["D_sem_modular"])))
        for r in nk7]
    write_csv(out / "two_axis_atlas.csv", two_axis + nk7_rows)

    nk7_dual = [r for r in nk7_rows if r["relation"] == "certified_level_rank_edge"]
    nk7_ctrl = [r for r in nk7_rows if r["relation"] != "certified_level_rank_edge"]
    nk7_local = [r["local_screening_distance"] for r in nk7_rows]
    nk7_interp = dict(
        source="frozen AG4 contraction_atlas.csv; AG4 was NOT re-run",
        block=[ARCH.theory_label(*t) for t in NK7_BLOCK],
        n_edges=len(nk7_rows), n_dual=len(nk7_dual), n_control=len(nk7_ctrl),
        dual_edges=[dict(edge=f"{r['theory_a']}|{r['theory_b']}",
                         D_sem=r["semantic_modular_distance"],
                         D_local=r["local_screening_distance"]) for r in nk7_dual],
        nondual_edges=[dict(edge=f"{r['theory_a']}|{r['theory_b']}",
                            D_sem=r["semantic_modular_distance"],
                            D_local=r["local_screening_distance"])
                       for r in nk7_ctrl],
        all_duals_semantically_zero=bool(
            all(r["semantic_modular_distance"] <= SEM_TOLERANCE for r in nk7_dual)),
        all_nonduals_semantically_positive=bool(
            all(r["semantic_modular_distance"] > SEM_TOLERANCE for r in nk7_ctrl)),
        local_distance_range=[float(min(nk7_local)), float(max(nk7_local))],
        dual_local_distances=[r["local_screening_distance"] for r in nk7_dual],
        control_local_distances=[r["local_screening_distance"] for r in nk7_ctrl],
        local_ordering_is_a_duality_classifier=bool(
            max(r["local_screening_distance"] for r in nk7_dual)
            < min(r["local_screening_distance"] for r in nk7_ctrl)
            or min(r["local_screening_distance"] for r in nk7_dual)
            > max(r["local_screening_distance"] for r in nk7_ctrl)),
        interpretation_not_new_experiment=True)

    # ---- AG5.8 verdicts ----
    confound = ("PRIMITIVE_BUDGET_CONFOUND_BROKEN"
                if separation == "EQUAL_BUDGET_SEPARATION_PASS"
                else "PRIMITIVE_BUDGET_CONFOUND_PERSISTS")
    dual_like = [r for r in two_axis + nk7_rows
                 if r["classification"] == "semantically_equivalent_dual_like"]
    ordinary = [r for r in two_axis + nk7_rows
                if r["classification"] == "ordinarily_distinct"]
    unexpected = [r for r in two_axis + nk7_rows
                  if r["classification"].endswith("UNEXPECTED")]
    two_axis_ok = (
        bool(dual_like) and bool(ordinary) and not unexpected
        and all(r["relation"] == "certified_level_rank_edge" for r in dual_like)
        and all(r["relation"] != "certified_level_rank_edge" for r in ordinary))
    two_axis_verdict = ("TWO_AXIS_ARCHITECTURE_PICTURE_SUPPORTED" if two_axis_ok
                        else "TWO_AXIS_ARCHITECTURE_PICTURE_NOT_SUPPORTED")

    summary = dict(
        campaign="architecture_geometry_v1/ag5", head_commit=_git_head(),
        python=platform.python_version(), numpy=np.__version__,
        block_members=block["members"], all_budgets_equal_24=block["all_equal_expected_budget"],
        n_edges=len(rows),
        equal_budget_separation=separation,
        Delta_budget=delta_budget,
        primitive_budget_verdict=confound,
        two_axis_verdict=two_axis_verdict,
        verdicts_are_independent=True,
        classification_counts=dict(
            semantically_equivalent_dual_like=len(dual_like),
            ordinarily_distinct=len(ordinary),
            reparameterization_like=sum(
                1 for r in two_axis + nk7_rows
                if r["classification"] == "reparameterization_like"),
            unexpected=len(unexpected)),
        nk7_frozen_block=nk7_interp,
        model_trained=False, new_metric_introduced=False,
        atlas_extension=["SU(2)_6", "SU(6)_2"])
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")

    if not args.no_plots:
        make_plot(out, two_axis, nk7_rows)

    print(json.dumps(dict(
        equal_budget_separation=separation, Delta_budget=delta_budget,
        primitive_budget_verdict=confound, two_axis_verdict=two_axis_verdict,
        dual_D_sem=[r["D_sem_modular"] for r in dual_rows],
        control_D_sem=[r["D_sem_modular"] for r in ctrl_rows]), indent=2))
    return 0


def make_plot(out: Path, two_axis, nk7_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    for ax, rows, title in (
            (axes[0], two_axis, "B12 block: fixed primitive budget 2NK = 24"),
            (axes[1], nk7_rows, "Frozen N+K = 7 block (AG4 outputs)")):
        for r in rows:
            dual = r["relation"] == "certified_level_rank_edge"
            ax.scatter(r["local_screening_distance"], r["semantic_modular_distance"],
                       c="red" if dual else "steelblue", s=140 if dual else 60,
                       marker="D" if dual else "o", zorder=3 if dual else 2,
                       edgecolors="k", linewidths=0.7)
            ax.annotate(f"{r['theory_a']}|{r['theory_b']}",
                        (r["local_screening_distance"], r["semantic_modular_distance"]),
                        fontsize=6.5, xytext=(5, 4), textcoords="offset points")
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.set_xlabel("local screening distance (SCREENING_FULL)")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(left=-0.05)
        ax.set_ylim(-0.02, 0.32)
    axes[0].set_ylabel("semantic modular distance (GW)")
    axes[0].text(0.5, 0.012, "local > 0, semantic = 0\ndual-like", fontsize=8,
                 color="darkred", ha="center")
    axes[0].text(0.5, 0.24, "local > 0, semantic > 0\nordinarily distinct",
                 fontsize=8, color="navy", ha="center")
    fig.suptitle("Two-axis architecture classification "
                 "(red diamonds = certified level-rank edges)")
    fig.tight_layout()
    fig.savefig(out / "two_axis_local_vs_semantic.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
