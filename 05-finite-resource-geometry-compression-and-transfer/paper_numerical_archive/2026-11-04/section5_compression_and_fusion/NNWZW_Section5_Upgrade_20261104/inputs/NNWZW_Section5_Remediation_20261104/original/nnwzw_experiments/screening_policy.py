"""Screening-tier policy for WZW experiment campaigns."""

from __future__ import annotations

from dataclasses import dataclass

TIER_0_REQUIRED = [
    "primitive finite-N kernel gates",
    "current covariance sanity",
    "normal-ordering controls",
    "negative controls",
]

TIER_1_REQUIRED = [
    "affine current OPE closure",
    "central/simple affine-pole checks",
    "gauge/current algebra consistency where applicable",
    "stability under seeds/widths sufficient for screening",
]

TIER_2_DIAGNOSTIC = [
    "Sugawara TT operator projection",
    "KZ residuals if currently unresolved",
    "direct MC composite-T smoke tests",
    "any finite-N Virasoro gate not yet certified",
]

TT_CENTRAL_LABEL = "TT_CENTRAL_BLOCKED_BY_FINITE_REGULATOR_COVARIANCE_BIAS"
TT_OPERATOR_LABEL = "TT_OPERATOR_RAW_SPECTATOR_BLOCKED_WITH_BASIS_INVARIANT_PARTIAL_RECOVERY"
TT_FULL_LABEL = "TT_FULL_FINITE_N_VIRASORO_UNCERTIFIED"
TT_COMBINED_LABEL = "SU2_SUGAWARA_TT_DIAGNOSTIC_UNRESOLVED_NOT_SCREENING_BLOCKER"

ALLOWED_CLAIM = (
    "The SU(2) affine/current construction is screenable, with TT/Sugawara Virasoro closure "
    "tracked as an unresolved finite-N diagnostic."
)
DISALLOWED_CLAIM = "Full finite-N SU(2) Sugawara Virasoro TT closure has been certified."


@dataclass(frozen=True)
class CandidateEvaluation:
    tier0_status: str
    tier1_status: str
    tier2_tt_status: str
    tier2_kz_status: str
    screening_status: str
    strict_virasoro_status: str
    allowed_claim: str
    blocked_claim: str
    notes: str


def evaluate_candidate(
    *,
    tier0_pass: bool,
    negative_control_pass: bool,
    tier1_pass: bool,
    tt_unresolved: bool,
    kz_unresolved: bool,
    strict_virasoro: bool,
) -> CandidateEvaluation:
    if not negative_control_pass:
        tier0_status = "SCREENING_FAIL_NEGATIVE_CONTROL"
    else:
        tier0_status = "PASS" if tier0_pass else "SCREENING_FAIL_REQUIRED_KERNEL"
    tier1_status = "PASS" if tier1_pass else "SCREENING_FAIL_AFFINE_CLOSURE"
    tier2_tt_status = TT_COMBINED_LABEL if tt_unresolved else "PASS_FINITE_N_VIRASORO"
    tier2_kz_status = "UNRESOLVED_KZ_DIAGNOSTIC" if kz_unresolved else "PASS"

    if not negative_control_pass:
        screening_status = "SCREENING_FAIL_NEGATIVE_CONTROL"
    elif not tier0_pass:
        screening_status = "SCREENING_FAIL_REQUIRED_KERNEL"
    elif not tier1_pass:
        screening_status = "SCREENING_FAIL_AFFINE_CLOSURE"
    elif tt_unresolved:
        screening_status = "SCREENING_PASS_WITH_TT_DIAGNOSTIC_UNRESOLVED"
    else:
        screening_status = "SCREENING_PASS_AFFINE_CURRENT_LEVEL"

    if strict_virasoro and tt_unresolved:
        strict_status = "STRICT_VIRASORO_BLOCKED_BY_TT_DIAGNOSTIC"
    else:
        strict_status = "PASS"

    notes = (
        f"{TT_CENTRAL_LABEL}; {TT_OPERATOR_LABEL}; {TT_FULL_LABEL}"
        if tt_unresolved
        else "TT finite-N Virasoro gate certified"
    )

    return CandidateEvaluation(
        tier0_status=tier0_status,
        tier1_status=tier1_status,
        tier2_tt_status=tier2_tt_status,
        tier2_kz_status=tier2_kz_status,
        screening_status=screening_status,
        strict_virasoro_status=strict_status,
        allowed_claim=ALLOWED_CLAIM,
        blocked_claim=DISALLOWED_CLAIM,
        notes=notes,
    )
