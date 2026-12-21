"""Kinematic gate: wraps the collaborator's exact root-system/central-charge
data from ``Wakimoto_claude.SimpleLieAlgebra``.

This module does not reimplement central-charge or dimension arithmetic; it
wraps the collaborator's existing, exact implementation and reports it as a
:class:`~nnwzw.verifiers.result.VerifierResult`.  ``SimpleLieAlgebra`` is the
canonical source for this data (see docs/PRE_DISCOVERY_VERIFIER_PROVENANCE.md)
and remains unmodified.

Important scope note (Architecture First discipline): a certified
central-charge *sum rule* for a level-rank pair is only asserted here when
the collaborator's own code already certifies it (currently: the C-type
``sp(n)_k <-> sp(k)_n`` pairing, sum = 2*n*k, from
``Wakimoto_claude.run_level_rank``).  For the B-odd/B-odd and resolved
B-even/D-odd correspondences ported into this engine, no such closed-form
sum rule is computed anywhere in the source tree the algebraic/modular/
categorical gates were ported from -- those gates work entirely in
representation-label / S-matrix space and never reference the Sugawara
central charge.  Rather than deriving a sum-rule constant from field-theory
lore and presenting it as a certified kinematic PASS, the kinematic gate for
those families reports both central charges as diagnostics and passes only
on basic arithmetic sanity (positive level, positive dimension, positive
dual Coxeter number, finite central charge).  See
docs/LEVELRANK_VERIFIERS.md for the full claim-boundary statement.
"""

from __future__ import annotations

from typing import Any

from Wakimoto_claude import SimpleLieAlgebra

from .result import VerifierResult

# Central-charge sum rules certified by the collaborator's own
# Wakimoto_claude.run_level_rank duals table, keyed by family.
# A: su(N)_k <-> su(k)_N, sum = Nk - 1
# B/D (same-family so(N)_k <-> so(k)_N, NOT the odd-B/B or resolved B/D
#      correspondences implemented here): sum = Nk / 2
# C: sp(n)_k <-> sp(k)_n, sum = 2 n k
CERTIFIED_C_SUM_RULE = "2 * n * k"


def lie_algebra_data(family: str, rank: int, level: int) -> dict[str, Any]:
    """Exact root-system / central-charge data for one (family, rank, level)."""
    g = SimpleLieAlgebra(family, rank)
    return {
        "family": family,
        "rank": rank,
        "level": level,
        "label": g.label(),
        "dim": g.dim,
        "h_vee": g.h_vee,
        "c_sugawara": g.c_sugawara(level),
    }


def kinematic_gate(family: str, rank: int, level: int) -> VerifierResult:
    """Basic-consistency kinematic gate for one algebra at one level.

    Checks the obvious representation-size constraints (positive rank,
    positive integer level, positive dimension and dual Coxeter number,
    finite positive central charge) using the collaborator's exact
    ``SimpleLieAlgebra`` data.  Does not by itself certify any level-rank
    correspondence.
    """
    data = lie_algebra_data(family, rank, level)
    checks = {
        "rank_positive": rank >= 1,
        "level_positive_integer": isinstance(level, int) and level >= 1,
        "dim_positive": data["dim"] > 0,
        "h_vee_positive": data["h_vee"] > 0,
        "c_sugawara_finite_positive": 0.0 < data["c_sugawara"] < float("inf"),
    }
    passed = all(checks.values())
    return VerifierResult(
        name=f"kinematic[{data['label']}_{level}]",
        layer="kinematic",
        passed=passed,
        status="KINEMATIC_CONSISTENT" if passed else "KINEMATIC_FAILED",
        inputs={"family": family, "rank": rank, "level": level},
        observables=data,
        expected={},
        residuals={},
        tolerances={},
        diagnostics={"checks": checks},
        provenance="Wakimoto_claude.SimpleLieAlgebra (NN-WZW canonical kinematic source)",
    )


def kinematic_pair_gate(
    source: tuple[str, int, int],
    dual: tuple[str, int, int],
    *,
    certified_sum_rule: float | None = None,
    sum_rule_tolerance: float = 1e-9,
) -> VerifierResult:
    """Kinematic gate for a level-rank pair (source, dual).

    ``source``/``dual`` are ``(family, rank, level)`` triples.  If
    ``certified_sum_rule`` is given, the pair must also satisfy
    ``c(source) + c(dual) == certified_sum_rule`` to within tolerance --
    use this only when the sum rule is independently certified elsewhere
    in the source material (currently: C-type only).  If omitted, the gate
    passes on basic arithmetic sanity of both sides only, and the two
    central charges are reported as diagnostics rather than checked against
    an assumed sum rule.
    """
    left = kinematic_gate(*source)
    right = kinematic_gate(*dual)
    c1 = left.observables["c_sugawara"]
    c2 = right.observables["c_sugawara"]
    total = c1 + c2

    residuals: dict[str, Any] = {}
    checks = {"source_basic_sanity": left.passed, "dual_basic_sanity": right.passed}
    if certified_sum_rule is not None:
        residual = abs(total - certified_sum_rule)
        residuals["sum_rule_residual"] = residual
        checks["certified_sum_rule"] = residual <= sum_rule_tolerance

    passed = all(checks.values())
    label = f"{left.observables['label']}_{source[2]}<->{right.observables['label']}_{dual[2]}"
    return VerifierResult(
        name=f"kinematic_pair[{label}]",
        layer="kinematic",
        passed=passed,
        status="KINEMATIC_SUM_RULE_CERTIFIED"
        if certified_sum_rule is not None and passed
        else ("KINEMATIC_CONSISTENT_NO_SUM_RULE" if passed else "KINEMATIC_FAILED"),
        inputs={"source": source, "dual": dual},
        observables={"c_source": c1, "c_dual": c2, "c_sum": total},
        expected={"certified_sum_rule": certified_sum_rule},
        residuals=residuals,
        tolerances={"sum_rule_tolerance": sum_rule_tolerance} if certified_sum_rule is not None else {},
        diagnostics={
            "checks": checks,
            "note": (
                "No certified central-charge sum rule exists in the ported source "
                "material for this correspondence; both charges are reported as "
                "diagnostics only."
                if certified_sum_rule is None
                else "Sum rule certified by Wakimoto_claude.run_level_rank duals table."
            ),
        },
        provenance="Wakimoto_claude.SimpleLieAlgebra (NN-WZW canonical kinematic source)",
    )
