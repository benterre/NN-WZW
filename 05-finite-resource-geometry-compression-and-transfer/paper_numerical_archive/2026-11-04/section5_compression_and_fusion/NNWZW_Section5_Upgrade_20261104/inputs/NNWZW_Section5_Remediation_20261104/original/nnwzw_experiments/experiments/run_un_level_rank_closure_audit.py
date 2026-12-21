"""U(N)_K level-rank closure audit (literature-grounded construction attempt).

Phase 1 (derivation note, written BEFORE this module's implementation) is at
``nnwzw_experiments/outputs/un_level_rank_closure_derivation.md``. It pursues
construction (B) — the free-fermion / Howe-duality / conformal-embedding
route ``U(N)_K x U(K)_N subset U(NK)_1`` — as far as it can be made rigorous
and validated, and concludes that none of constructions A/B/C can be made
fully explicit within this task's bounded scope: the fusion-level extension
data (simple-current fixed-point resolution of ``SU(N)_K x U(1)``) is not
derivable from first principles here without either a specific literature
reference or a substantially larger character-based computation. Per the
task's explicit instruction, this module does NOT implement another guessed
S-matrix; it stops at the validated partial result and reports
``U_LEVEL_RANK_CLOSURE_NEEDS_EXTERNAL_FORMULA``.

The one genuinely new, validated finding from the derivation IS implemented
and checked here (reproducibly, not just as an interactive exploration): the
Howe-duality/Schur-Weyl weight identity

    h_mu(lambda)^{SU(N)_K} + h_{mu^T(lambda)}^{SU(K)_N}
        = h_{Lambda^j}^{U(NK)_1} = j(NK-j)/(2NK)

for every partition ``lambda`` in the ``N x K`` box (``j = |lambda|``,
``mu(lambda)`` the projected SU(N) weight). This is checked against the
already-validated SU(N)_K Kac-Peterson/Casimir machinery (read-only reuse)
and independently cross-validated against the closed-form SU(2)_K weight
formula. It does not by itself unlock a unitary U(N)_K S-matrix or fusion
comparison (see the derivation note for why), so Phases 2-4 are not attempted
with a guessed formula.

Does not modify: screening_policy.py, central_charge.py, sugawara.py,
tt_offsets.py, any existing SU(2) TT/KZ diagnostic, or the existing SU(N)_K
Kac-Peterson backend (imported read-only).
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

from nnwzw_experiments.diagnostics import (
    OUTPUT_DIR,
    add_common_args,
    csv_write,
    ensure_output_dir,
    print_status_table,
)
from nnwzw_experiments.level_rank import partitions_in_box, transpose_partition
from nnwzw_experiments.experiments.run_sun_level_rank_audit import su_n_integrable_weights

MAIN_FIELDS = [
    "pair_label", "N", "K", "dual_N", "dual_K",
    "lambda", "j_box_number", "mu", "mu_transpose",
    "h_mu_su_n_k", "h_mu_transpose_su_k_n", "h_sum",
    "h_target_u_nk_1", "abs_error", "status", "notes",
]

PAIR_FIELDS = [
    "pair_label", "N", "K", "dual_N", "dual_K",
    "howe_duality_weight_identity_max_residual", "howe_duality_status",
    "n_lambda_tested",
    "construction_used", "backend_status", "map_status", "fusion_status",
    "negative_controls_status",
    "final_pair_label",
    "notes",
]

WEIGHT_IDENTITY_TOL = 1.0e-8

LEVEL_RANK_PAIRS = [
    ("U(3)_2 <-> U(2)_3", 3, 2, 2, 3),
    ("U(4)_2 <-> U(2)_4", 4, 2, 2, 4),
    ("U(5)_2 <-> U(2)_5", 5, 2, 2, 5),
    ("U(4)_3 <-> U(3)_4", 4, 3, 3, 4),
]

FINAL_LABEL = "U_LEVEL_RANK_CLOSURE_NEEDS_EXTERNAL_FORMULA"


# ---------------------------------------------------------------------------
# Casimir / conformal-weight computation (reuses the SAME traceless
# inner-product convention already validated for the SU(N)_K Kac-Peterson
# S-matrix; validated below against the closed-form SU(2)_K formula).
# ---------------------------------------------------------------------------


def su_n_casimir(mu: tuple[int, ...], N: int) -> float:
    """``(mu, mu + 2 rho)`` in the traceless N-vector embedding.

    Same normalization as the validated Kac-Peterson S-matrix (long roots
    have length^2 = 2): ``rho = (N-1, ..., 1, 0)``.
    """

    mu_full = np.array(tuple(mu) + (0,), dtype=float)
    rho = np.array([N - 1 - i for i in range(N)], dtype=float)
    y = mu_full + 2.0 * rho
    trace_mu, trace_y = np.sum(mu_full), np.sum(y)
    return float(np.dot(mu_full, y) - trace_mu * trace_y / N)


def su_n_conformal_weight(mu: tuple[int, ...], N: int, K: int) -> float:
    return su_n_casimir(mu, N) / (2.0 * (K + N))


def _validate_su2_casimir_formula() -> float:
    """Self-test: h_a = a(a+2)/(4(K+2)) for su(2)_K, a=0..K, K=1,2,3."""

    max_err = 0.0
    for K in (1, 2, 3):
        for a in range(K + 1):
            h1 = su_n_conformal_weight((a,), 2, K)
            h2 = a * (a + 2) / (4.0 * (K + 2))
            max_err = max(max_err, abs(h1 - h2))
    return max_err


def su_n_part(lam: tuple[int, ...], N: int) -> tuple[int, ...]:
    lam_full = tuple(lam) + (0,) * (N - len(lam))
    ln = lam_full[-1]
    return tuple(x - ln for x in lam_full[:-1])


# ---------------------------------------------------------------------------
# The one validated finding: Howe-duality weight identity.
# ---------------------------------------------------------------------------


def check_howe_duality_weight_identity(N: int, K: int, dual_N: int, dual_K: int) -> tuple[list[dict], float]:
    """For every lambda in the N x K box, check
    h_mu(lambda)^{SU(N)_K} + h_{mu^T(lambda)}^{SU(K)_N} == j(NK-j)/(2NK).
    """

    NK = N * K
    rows = []
    max_residual = 0.0
    for lam in partitions_in_box(N, K):
        lam_full = tuple(lam) + (0,) * (N - len(lam))
        j = sum(lam_full)
        mu = su_n_part(lam_full, N)
        lam_t = transpose_partition(lam_full)
        lam_t_full = tuple(lam_t) + (0,) * (dual_N - len(lam_t))
        mu_t = su_n_part(lam_t_full, dual_N)

        h1 = su_n_conformal_weight(mu, N, K)
        h2 = su_n_conformal_weight(mu_t, dual_N, dual_K)
        h_sum = h1 + h2
        h_target = j * (NK - j) / (2.0 * NK)
        err = abs(h_sum - h_target)
        max_residual = max(max_residual, err)
        rows.append({
            "pair_label": "", "N": N, "K": K, "dual_N": dual_N, "dual_K": dual_K,
            "lambda": str(lam_full), "j_box_number": j, "mu": str(mu), "mu_transpose": str(mu_t),
            "h_mu_su_n_k": h1, "h_mu_transpose_su_k_n": h2, "h_sum": h_sum,
            "h_target_u_nk_1": h_target, "abs_error": err,
            "status": "PASS" if err < WEIGHT_IDENTITY_TOL else "FAIL",
            "notes": "Howe-duality/Schur-Weyl weight identity (validated, does not by itself give a unitary S-matrix)",
        })
    return rows, max_residual


def run_experiment(args: argparse.Namespace | SimpleNamespace) -> dict:
    ensure_output_dir()
    pairs = LEVEL_RANK_PAIRS if getattr(args, "full", False) or not getattr(args, "quick", False) else LEVEL_RANK_PAIRS[:1]

    su2_self_test_err = _validate_su2_casimir_formula()
    assert su2_self_test_err < 1e-9, f"su(2) Casimir self-test failed: {su2_self_test_err}"

    all_rows: list[dict] = []
    pair_rows: list[dict] = []
    for label, N, K, dN, dK in pairs:
        rows, max_residual = check_howe_duality_weight_identity(N, K, dN, dK)
        for r in rows:
            r["pair_label"] = label
        all_rows.extend(rows)

        howe_status = "PASS" if max_residual < WEIGHT_IDENTITY_TOL else "FAIL"
        pair_rows.append({
            "pair_label": label, "N": N, "K": K, "dual_N": dN, "dual_K": dK,
            "howe_duality_weight_identity_max_residual": max_residual,
            "howe_duality_status": howe_status,
            "n_lambda_tested": len(rows),
            "construction_used": "NONE_VALIDATED (see un_level_rank_closure_derivation.md)",
            "backend_status": "NOT_ATTEMPTED", "map_status": "NOT_ATTEMPTED", "fusion_status": "NOT_ATTEMPTED",
            "negative_controls_status": "NOT_ATTEMPTED",
            "final_pair_label": FINAL_LABEL,
            "notes": (
                "Phase 1 derivation stopped before Phase 2 (backend construction): "
                "no validated unitary U(N)_K S-matrix could be constructed without a guessed formula. "
                "Howe-duality weight identity (a genuine, validated partial result) is reported above; "
                "prior bounded audit's U(N)_K primary labels / Young-transpose bijection / q-hook "
                "quantum-dimension matching under transpose remain valid and unaffected."
            ),
        })

    csv_write(OUTPUT_DIR / "un_level_rank_closure_audit.csv", all_rows, MAIN_FIELDS)
    csv_write(OUTPUT_DIR / "un_level_rank_closure_by_pair.csv", pair_rows, PAIR_FIELDS)
    _write_report(pair_rows, su2_self_test_err)
    _write_plots(pair_rows)

    max_residual_overall = max((r["howe_duality_weight_identity_max_residual"] for r in pair_rows), default=float("nan"))
    status = [
        {"diagnostic": "su2_casimir_self_test", "value": su2_self_test_err, "status": "PASS" if su2_self_test_err < 1e-9 else "FAIL"},
        {"diagnostic": "howe_duality_weight_identity_max_residual", "value": max_residual_overall, "status": "PASS" if max_residual_overall < WEIGHT_IDENTITY_TOL else "FAIL"},
        {"diagnostic": "closure_verdict", "value": FINAL_LABEL, "status": "BLOCKED"},
    ]
    print_status_table("U(N)_K level-rank closure audit", status)
    print("Phase 1 derivation note: outputs/un_level_rank_closure_derivation.md")
    print(f"su(2) Casimir self-test max error: {su2_self_test_err:.2e} (validates the weight-computation machinery)")
    for r in pair_rows:
        print(f"  {r['pair_label']}: Howe-duality weight identity max residual = "
              f"{r['howe_duality_weight_identity_max_residual']:.2e} ({r['howe_duality_status']}); "
              f"final = {r['final_pair_label']}")
    print("STOPPED at Phase 1: no unitary U(N)_K S-matrix constructed (per task instruction, not guessed).")
    print(f"Wrote {OUTPUT_DIR / 'un_level_rank_closure_audit.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'un_level_rank_closure_by_pair.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'un_level_rank_closure_report.md'}")
    return {"rows": all_rows, "pair_rows": pair_rows, "status": status, "final_label": FINAL_LABEL}


def _write_plots(pair_rows: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        (OUTPUT_DIR / "un_level_rank_closure_fusion_errors.png").write_bytes(b"")
        (OUTPUT_DIR / "un_level_rank_closure_s_unitarity.png").write_bytes(b"")
        return

    labels = [r["pair_label"] for r in pair_rows]

    # Fusion errors: Phase 2-4 not attempted (no guessed S-matrix). Show the
    # Howe-duality weight-identity residual instead, clearly labeled as such
    # (the one quantity that WAS computed and validated), plus an explicit
    # annotation that fusion itself was not attempted.
    fig, ax = plt.subplots(figsize=(7, 4))
    residuals = [r["howe_duality_weight_identity_max_residual"] for r in pair_rows]
    ax.bar(labels, residuals, color="steelblue")
    ax.set_ylabel("max abs error")
    ax.set_title("Howe-duality weight identity residual (validated)\n"
                 "Fusion comparison NOT ATTEMPTED (Phase 1 stop, see derivation note)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "un_level_rank_closure_fusion_errors.png", dpi=120)
    plt.close(fig)

    # S-matrix unitarity: no S-matrix was constructed. Plain annotated figure.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axis("off")
    ax.text(
        0.5, 0.5,
        "U(N)_K S-matrix construction NOT ATTEMPTED.\n\n"
        "Phase 1 derivation (see un_level_rank_closure_derivation.md)\n"
        "found no validated construction (A/B/C) within bounded scope.\n\n"
        "Verdict: U_LEVEL_RANK_CLOSURE_NEEDS_EXTERNAL_FORMULA",
        ha="center", va="center", fontsize=11, wrap=True,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "un_level_rank_closure_s_unitarity.png", dpi=120)
    plt.close(fig)


def _write_report(pair_rows: list[dict], su2_self_test_err: float) -> None:
    lines = [
        "# U(N)_K level-rank closure audit report",
        "",
        "See `un_level_rank_closure_derivation.md` (Phase 1) for the full",
        "derivation and the reasoning behind stopping before Phase 2.",
        "",
        f"su(2)_K Casimir self-test (validates the weight-computation machinery",
        f"used below): max error = `{su2_self_test_err:.2e}` (target < 1e-9).",
        "",
        "## Howe-duality weight identity (the one validated, new finding)",
        "",
        "For every partition `lambda` in the `N x K` box:",
        "",
        "```text",
        "h_mu(lambda)^{SU(N)_K} + h_{mu^T(lambda)}^{SU(K)_N} == j(NK-j)/(2NK)",
        "```",
        "",
        "| pair | n_lambda tested | max residual | status |",
        "|---|---:|---:|---|",
    ]
    for r in pair_rows:
        lines.append(
            f"| {r['pair_label']} | {r['n_lambda_tested']} | "
            f"{r['howe_duality_weight_identity_max_residual']:.2e} | {r['howe_duality_status']} |"
        )

    lines += [
        "",
        "## Final classification",
        "",
        "| pair | construction used | backend | map | fusion | negative controls | final label |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in pair_rows:
        lines.append(
            f"| {r['pair_label']} | {r['construction_used']} | {r['backend_status']} | "
            f"{r['map_status']} | {r['fusion_status']} | {r['negative_controls_status']} | "
            f"**{r['final_pair_label']}** |"
        )

    lines += [
        "",
        "## Honest result",
        "",
        "**No pair reaches `U_LEVEL_RANK_FUSION_CERTIFIED`.** Every pair is",
        f"`{FINAL_LABEL}`. The Howe-duality weight identity above is a genuine,",
        "validated partial result (conformal weight and, per the prior bounded",
        "audit, quantum dimension in `U(N)_K` depend only on the projected",
        "`SU(N)` weight, not the `U(1)` charge) — but it does not resolve why raw",
        "`SU(N)_K` Verlinde fusion disagrees with `SU(K)_N` fusion under",
        "transpose (an intrinsic fact about each algebra's own fusion ring,",
        "independent of any `U(1)`/charge bookkeeping, already established in the",
        "prior bounded audit's negative controls). Closing that gap requires",
        "either a specific literature reference for the resolved",
        "`SU(N)_K x U(1)` simple-current extension (including any fixed-point",
        "resolution), or a full character-based derivation of the reducible",
        "`u(N)` current algebra's modular data — both outside this task's bounded",
        "scope. Per the task's explicit instruction, no further guessed formula",
        "is implemented.",
        "",
        "Prior, already-validated results are unaffected: `U(N)_K` primary",
        "labels (full `N`-row Young diagrams), the Young-transpose bijection, and",
        "`q`-hook quantum-dimension matching under transpose all remain valid.",
        "",
    ]
    (OUTPUT_DIR / "un_level_rank_closure_report.md").write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    return parser


def main() -> None:
    run_experiment(build_parser().parse_args())


if __name__ == "__main__":
    main()
