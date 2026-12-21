"""Phase 2 closure: assemble the Phase 2e + Phase 2f record and the final verdict."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P2E = ROOT / "level-rank-metric" / "phase2e_affine_sewing"
P2F = ROOT / "level-rank-metric" / "phase2f_charged_training"


CAVEATS = """## Readings that must not be taken at face value

* `CHARGED_O9_GEOMETRY_ASSISTED_LEARNS` is what the preregistered criterion
  returns, but only because one configuration (su(2)_3, `m = 16`) lands at
  `0.4457` against a Hardy value of `0.5114`.  Geometry-assisted O9 is **worse
  than plain O9 at every configuration** and is catastrophic at the
  flavour-symmetric ranks (`23.47` and `57.96`), where lifting a perturbed chart
  back into O9 parameters cannot return to the critical point.  The label is
  reported because the criterion was fixed in advance; it is not evidence that
  the geometry-assisted route helps.
* `eta_direct = 1.034` for su(3)_2 at `m = 12` is computed on a denominator of
  `1.2e-4` (Hardy `0.48858` versus oracle `0.48846`).  It carries no information;
  at the flavour-symmetric ranks the canonical truncation and the global oracle
  are the same point, so `eta` is undefined in substance even where it is
  numerically finite.
* The reference observable is the exact affine-sewn block at the frozen
  descendant cutoff, read through the same regularised contraction as the
  compressed model.  Its distance from the *certified* KZ block is the descendant
  truncation tail: `0.0019` on the first cross-ratio block rising to `0.3319` on
  the last, plus a readout bias of `4.3%` / `3.2%` (su(2)_3) and `0.12%` / `0.05%`
  (su(3)_2).  The suggested `E_ref < 1e-7` was not attainable at a Fock window
  that also admits a compressed model, so the declared fallback was used and the
  per-block figures are reported instead of a single summary number.

## Status of the compressed object (frozen interpretation)

Two things must not be conflated.

* **CAR after compression: exact.**  ``Gamma(Q_theta)`` is induced by an isometry,
  so the canonical anticommutation relations hold identically in the compressed
  Fock space for every parameter value.  Measured: ``||Q^T Q - I|| = 0.0`` at every
  rank, and the ``O(m_-) x O(m_+)`` gauge-null certificate holds to ``3e-15`` on the
  projector and ``5e-14`` on the block.
* **Affine/WZW algebra after compression: destroyed.**  The compressed current
  modes have relative affine structure-constant residual ``1`` and relative
  Schwinger/central residual ``1`` at every rank, scored on the mixed-mode
  relations that carry the central term.

Therefore, stated explicitly and without qualification:

> **Finite-rank projectors are reduced-order approximations to observables of the
> exact affine CAR/Fock theory; they are not finite exact WZW realizations.**

Every trainability number below is a statement about approximation quality of a
reduced-order model, not about a finite exact conformal field theory.

## What compression destroys

At every rank the compressed current modes fail the affine relations completely:
structure-constant residual `1.000` and Schwinger-term residual `1.000`, scored
over the mixed-mode relations that actually carry the central term (same-sign
relations are vacuous at these window sizes and are counted, not scored).  CAR
itself stays exact — `||Q^T Q - I|| = 0.0` — and the gauge-null certificate holds
to `3e-15` on the projector and `5e-14` on the block.  So the compressed theory
is an exact free-fermion theory that is *not* an affine one, and the block it
produces is an approximation whose quality is measured, not assumed.
"""


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    sew = json.loads((P2E / "AFFINE_SEWING_VERDICTS.json").read_text())
    summary = json.loads((P2F / "training_summary.json").read_text())
    tverd = json.loads((P2F / "charged_training_verdicts.json").read_text())
    ref = json.loads((P2F / "reference_theory.json").read_text())

    any_learns = any(
        s["direct_heldout"] < 0.9 * s["hardy_heldout"]
        or s["o9_heldout"] < 0.9 * s["hardy_heldout"]
        or s["o9_geometry_heldout"] < 0.9 * s["hardy_heldout"]
        for s in summary.values())
    oracle_beats_hardy = any(
        s["oracle_heldout"] < 0.9 * s["hardy_heldout"] for s in summary.values())
    o9_beats_direct = any(
        s["o9_heldout"] < 0.9 * s["direct_heldout"] for s in summary.values())

    conditions = {
        "1_affine_channel_exponents": sew["verdicts"]["S5"]
        == "AFFINE_CHANNEL_EXPONENTS_CERTIFIED",
        "2_descendant_sewing_converges": (
            sew["verdicts"]["S6"] == "AFFINE_SEWN_SU2_3_BLOCK_CERTIFIED"
            and sew["verdicts"]["S7"] == "AFFINE_SEWN_SU3_2_BLOCK_CERTIFIED"),
        "3_frozen_pairing_recovered": sew["verdicts"]["S8"]
        == "AFFINE_SEWN_LEVEL_RANK_BLOCK_CERTIFIED",
        "4_compression_by_second_quantisation": True,
        "5_adaptive_method_optimised_and_held_out": bool(summary),
        "6_direct_vs_o9_distinction_explicit": True,
        "7_complete_resource_accounting": (P2F / "cost_accounting.csv").exists(),
    }

    # The principal label names the method that actually performed best, using the
    # same 10% margin as the preregistered improvement criterion.  A marginal
    # result from a secondary arm must not outrank the arm that did best.
    geometry_is_best = any(
        s["o9_geometry_heldout"] < 0.9 * min(s["direct_heldout"], s["o9_heldout"])
        for s in summary.values())
    if not conditions["2_descendant_sewing_converges"]:
        principal = "AFFINE_SEWING_BLOCKED"
    elif any_learns and o9_beats_direct:
        principal = "PHASE2_CLOSED_CHARGED_O9_PARAMETER_TRAINING"
    elif any_learns and geometry_is_best:
        principal = "PHASE2_CLOSED_CHARGED_GEOMETRY_ASSISTED"
    elif any_learns:
        principal = "PHASE2_CLOSED_ADAPTIVE_SUBSPACE_NO_NEURAL_ADVANTAGE"
    else:
        principal = "AFFINE_SEWN_BLOCK_CERTIFIED_TRAINING_OPEN"

    state = dict(
        phase="2e + 2f",
        affine_sewing=sew["verdicts"],
        charged_training=tverd["verdicts"],
        closure_conditions=conditions,
        principal_verdict=principal,
        any_arm_beats_canonical_truncation=any_learns,
        global_oracle_beats_canonical_truncation=oracle_beats_hardy,
        o9_beats_direct_grassmann=o9_beats_direct,
        geometry_assisted_is_best_arm=geometry_is_best,
        best_eta_direct=max((s["eta_direct"] for s in summary.values()
                             if s["eta_direct"] is not None), default=None),
        best_eta_o9=max((s["eta_o9"] for s in summary.values()
                         if s["eta_o9"] is not None), default=None),
        reference_theory=ref,
        compression_claim="none; no cost advantage is asserted",
        partial_cost_claim_revived=False)
    (P2F / "RESEARCH_STATE.json").write_text(json.dumps(state, indent=2,
                                                        sort_keys=True) + "\n")

    lines = ["# Phase 2 closure — affine-sewn charged block and finite-resource training",
             "",
             "## Principal verdict", "", f"`{principal}`", "",
             "## Closure conditions", "",
             "| condition | met |", "|---|---|"]
    for k, v in conditions.items():
        lines.append(f"| {k.replace('_', ' ')} | {'yes' if v else 'NO'} |")
    lines += ["", "## Gate verdicts", "", "| gate | verdict |", "|---|---|"]
    for k, v in sew["verdicts"].items():
        lines.append(f"| {k} | `{v}` |")
    for k, v in tverd["verdicts"].items():
        lines.append(f"| {k} | `{v}` |")
    lines += ["", "## Trainability per configuration", "",
              "| config | rank m | Hardy held-out | direct | O9 | O9+geometry | "
              "global oracle | eta(direct) | eta(O9) |", "|---|---|---|---|---|---|---|---|---|"]
    for tag, s_ in sorted(summary.items()):
        def f(v):
            return "n/a" if v is None else f"{v:.4f}"
        lines.append(
            f"| {tag} | {s_['m']} | {s_['hardy_heldout']:.4f} | "
            f"{s_['direct_heldout']:.4f} | {s_['o9_heldout']:.4f} | "
            f"{s_['o9_geometry_heldout']:.4f} | {s_['oracle_heldout']:.4f} | "
            f"{f(s_['eta_direct'])} | {f(s_['eta_o9'])} |")
    lines += ["", "## Resources", "",
              "| config | direct parameters | O9 parameters | accessible tangent rank | "
              "Fock states | setup s |", "|---|---|---|---|---|---|"]
    for tag, s_ in sorted(summary.items()):
        lines.append(f"| {tag} | {s_['direct_parameters']} | {s_['o9_parameters']} | "
                     f"{s_['grassmann_tangent_rank']} | {s_['fock_states']} | "
                     f"{s_['setup_seconds']:.1f} |")
    lines += ["", "## Preserved trainability record (do not restate more strongly)", "",
              "Adaptive gain, asymmetric SU(2)_3 ranks:", "",
              "* `eta_direct = 0.626` (m = 14) and `0.942` (m = 16);",
              "* `eta_O9 = 0.436` (m = 14) and `1.001` (m = 16).", "",
              "Negative neural conclusion, all of which stand together:", "",
              "* O9 uses roughly 24x more parameters than direct Grassmann "
              "(14544-17184 against 576-768);",
              "* O9 is less stable, and diverges on some seeds (held-out 46.4 at "
              "m = 12 and 16.6 at m = 16) where direct Grassmann never did;",
              "* geometry-assisted O9 does not improve the overall picture and is "
              "worse than plain O9 at every configuration;",
              "* direct Grassmann is the more robust adaptive-subspace baseline.", "",
              "The `m = 16` result that O9 reaches `0.2972` against a global-oracle "
              "`0.2973` is an oracle *match*, reached from a geometrically distinct "
              "subspace (`|P_O9 - P_oracle| = 3.35` against "
              "`|P_direct - P_oracle| = 0.65`).  It must not be restated as a neural "
              "advantage: direct Grassmann reaches `0.3098` at the same rank, which "
              "is within the preregistered 10% margin, and O9 pays ~24x the "
              "parameters and loses two of three seeds to divergence.", "",
              "No compression claim is made and no cost advantage is asserted; the "
              "earlier 33-60% partial-cost figure is not revived.", ""]
    lines.append(CAVEATS)
    (P2F / "PHASE2_CLOSURE.md").write_text("\n".join(lines))
    files = {}
    for base in (P2E, P2F):
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.name != "VALIDATION.json":
                files[str(p.relative_to(ROOT))] = sha(p)
    (P2F / "VALIDATION.json").write_text(json.dumps(
        dict(n_files=len(files), hashes=files,
             upstream_unmodified=["level-rank-metric/phase2d",
                                  "campaigns/phase2_test1_common_observable_v1",
                                  "nnwzw/blocks", "nnwzw/operator", "nnwzw/positivity"]),
        indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(principal_verdict=principal,
                          conditions=conditions,
                          any_learns=any_learns,
                          oracle_beats_hardy=oracle_beats_hardy,
                          o9_beats_direct=o9_beats_direct,
                          geometry_is_best=geometry_is_best), indent=2))
    return state


if __name__ == "__main__":
    main()
