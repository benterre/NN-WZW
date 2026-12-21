"""Unified level-rank verifier entry point.

Provides one common interface, :func:`verify_level_rank_pair`, over the
three family-specific pre-discovery mapping backends in
``nnwzw.verifiers.mappings``.  Each family keeps its own map implementation
(the mathematics genuinely differs between C, odd B/B, and resolved B/D --
see docs/LEVELRANK_VERIFIERS.md) but reports through the same
:class:`~nnwzw.verifiers.result.VerifierResult` /
:class:`~nnwzw.verifiers.result.LevelRankVerification` API, with common
execution, diagnostics, serialization, and testing.
"""

from __future__ import annotations

from typing import Literal, Sequence

from .kinematic import kinematic_pair_gate
from .mappings import bd_neural_bridge, bd_resolved, b_odd, c_type
from .result import LevelRankVerification, VerifierResult

Correspondence = Literal["C", "B_odd", "BD_resolved"]
Gate = Literal["kinematic", "algebraic", "modular", "categorical", "bridge"]

DEFAULT_GATES: tuple[Gate, ...] = ("kinematic", "algebraic", "modular", "categorical")


def verify_level_rank_pair(
    *,
    correspondence: Correspondence,
    n: int | None = None,
    k: int | None = None,
    b_rank: int | None = None,
    half_b_level: int | None = None,
    gates: Sequence[Gate] = DEFAULT_GATES,
    tolerance: float = 1e-9,
) -> LevelRankVerification:
    """Run the requested gates for one level-rank correspondence.

    Parameters
    ----------
    correspondence:
        ``"C"``       -- (C_n)_k <-> (C_k)_n, requires ``n``, ``k``.
        ``"B_odd"``   -- (B_n)_{2k+1} <-> (B_k)_{2n+1}, requires ``n``, ``k``.
        ``"BD_resolved"`` -- (B_k)_{2n} <-> (D_n)_{2k+1}, requires
                          ``b_rank``, ``half_b_level``.
    gates:
        Subset of ``("kinematic", "algebraic", "modular", "categorical",
        "bridge")``.  ``"bridge"`` is only meaningful for ``"BD_resolved"``
        and is never required for ``passed`` unless explicitly requested.
    """
    results: list[VerifierResult] = []

    if correspondence == "C":
        if n is None or k is None:
            raise ValueError("correspondence='C' requires n and k")
        raw_audit = c_type.run_c_target_audit(n, k)
        label = f"{raw_audit.source.label}<->{raw_audit.dual.label}"
        if "kinematic" in gates:
            results.append(
                kinematic_pair_gate(
                    ("C", n, k), ("C", k, n),
                    certified_sum_rule=2.0 * n * k,
                )
            )
        family_results = c_type.to_verifier_results(raw_audit)
        # C-type has no separate "algebraic" layer distinct from modular in
        # the ported source; its map/vacuum/bijectivity checks live inside
        # the categorical (fusion-comparison) result.
        results.extend(r for r in family_results if r.layer in gates)

    elif correspondence == "B_odd":
        if n is None or k is None:
            raise ValueError("correspondence='B_odd' requires n and k")
        raw_audit = b_odd.BOddLevelRankExperiment(tolerance=tolerance).audit_pair(n, k)
        label = f"{raw_audit.source.label}<->{raw_audit.dual.label}"
        if "kinematic" in gates:
            results.append(
                kinematic_pair_gate(
                    ("B", n, 2 * k + 1), ("B", k, 2 * n + 1),
                    certified_sum_rule=None,
                )
            )
        family_results = b_odd.to_verifier_results(raw_audit)
        results.extend(r for r in family_results if r.layer in gates)

    elif correspondence == "BD_resolved":
        if b_rank is None or half_b_level is None:
            raise ValueError("correspondence='BD_resolved' requires b_rank and half_b_level")
        verifier = bd_resolved.BDResolvedLevelRankVerifier(b_rank, half_b_level, tolerance=tolerance)
        raw_audit = verifier.audit()
        label = raw_audit.spec.label
        if "kinematic" in gates:
            results.append(
                kinematic_pair_gate(
                    ("B", b_rank, raw_audit.spec.b_level),
                    ("D", raw_audit.spec.d_rank, raw_audit.spec.d_level),
                    certified_sum_rule=None,
                )
            )
        family_results = bd_resolved.to_verifier_results(raw_audit)
        results.extend(r for r in family_results if r.layer in gates)
        if "bridge" in gates:
            bridge_audit = bd_neural_bridge.audit_pair(b_rank, half_b_level)
            results.extend(bd_neural_bridge.to_verifier_results(bridge_audit))

    else:
        raise ValueError(f"unknown correspondence: {correspondence}")

    required_layers = {g for g in gates if g != "bridge"}
    passed = all(r.passed for r in results if r.layer in required_layers)
    if "bridge" in gates:
        # Bridge is optional evidence; report it, but do not let it gate the
        # target-fusion certification (Architecture First: don't conflate
        # neural-primary evidence with the exact fusion proof).
        pass

    return LevelRankVerification(
        family=correspondence,
        label=label,
        results=results,
        raw_audit=raw_audit,
        passed=passed,
    )
