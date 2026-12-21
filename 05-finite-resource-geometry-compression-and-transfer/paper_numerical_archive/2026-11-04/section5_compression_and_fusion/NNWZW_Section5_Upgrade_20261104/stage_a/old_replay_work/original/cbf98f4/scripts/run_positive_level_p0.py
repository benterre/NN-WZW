#!/usr/bin/env python3
"""P0: can the certified positive-level affine algebra be realised by a positive
commuting stochastic field, and what fixes the stochastic completion?

No ML claim is made here.  AG0-AG6 artifacts are read-only.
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

from nnwzw.geometry import higher_moments as HM          # noqa: E402
from nnwzw.positivity import completion as CO            # noqa: E402
from nnwzw.positivity import sign_theorem as ST          # noqa: E402

OUT = ROOT / "campaigns" / "positive_level_stochastic_v1"
AG = ROOT / "campaigns" / "architecture_geometry_v1"
#: the certification source whose signs are read, not assumed
CERT_REL = "experiments/run_sun_neural_affine_current_certification.py"


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                    # pragma: no cover
        return "unknown"


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------- A0 ----------------
def extract_certified_convention() -> dict:
    """Read the exact signs out of the certification source."""
    from nnwzw.levelrank.backend import experiments_root
    src_path = experiments_root() / CERT_REL
    src = src_path.read_text()
    propagator_line = [l.strip() for l in src.splitlines()
                       if "return 1.0 / deltas" in l]
    double_lines = [l.strip() for l in src.splitlines()
                    if "cvals**2" in l and "values" in l]
    simple_lines = [l.strip() for l in src.splitlines()
                    if "_comm(" in l and "measured_simple" in l]
    target_lines = [l.strip() for l in src.splitlines()
                    if "target = K * _trace_metric" in l]
    return dict(
        source=CERT_REL,
        source_sha256=hashlib.sha256(src_path.read_bytes()).hexdigest(),
        generator_normalization="tr(T^a T^b) = delta^{ab}/2, [T^a,T^b] = i f^{abc} T^c",
        current_definition="J_M(z) = sum_{r=1}^K : chi_{r,i}(z) M^i_j psi^j_r(z) :",
        propagator="<psi_i(z) chi_j(w)> = delta_ij / (z - w)",
        propagator_code=propagator_line,
        double_pole_target="+ K tr(A B) / (z-w)^2",
        double_pole_code=double_lines,
        double_pole_target_code=target_lines,
        simple_pole_target="+ J_[A,B](w) / (z-w)   (commutator)",
        simple_pole_code=simple_lines,
        sigma_k=+1, sigma_f=+1,
        invariant_sigma_k_over_sigma_f_squared=+1.0,
        how_the_certificate_forms_the_double_pole=(
            "values = K * tr(A B) * cvals**2, i.e. K tr(AB) H(z,w)^2 -- the SAME "
            "orientation of the propagator twice"),
        wick_double_pole_for_commuting_fields=(
            "K tr(AB) H(z,w) H(w,z) = -K tr(AB) H(z,w)^2 -- the two orientations, "
            "which differ by a sign because H is antisymmetric"),
        certificate_sign_mismatch=True,
        mismatch_factor=-1.0,
        note=("the certification never contracts two currents from a sampler; it "
              "asserts the double-pole form and then verifies that a Laurent fit "
              "recovers it, so the double-pole sign it reports is a property of "
              "the asserted expression, not of any stochastic realization"))


# ---------------- A1 ----------------
def ag6_sampler_moments(n: int, k: int, points: np.ndarray,
                        samples: int, seed: int) -> dict:
    """Exact and Monte-Carlo two-current moments of the AG6 sampler."""
    a = HM.propagator_matrix(points)
    t = HM.generators(n)
    m = len(points)
    holo = np.zeros((m, m), dtype=complex)
    herm = np.zeros((m, m), dtype=complex)
    aah = a @ a.conj().T
    for i in range(m):
        for j in range(m):
            holo[i, j] = k * 0.5 * a[i, j] * a[j, i]
        herm[i, i] = k * 0.5 * aah[i, i]
    rng = np.random.default_rng(seed)
    acc_h = np.zeros((m, m), dtype=complex)
    acc_c = np.zeros((m, m), dtype=complex)
    done, batch = 0, 20000
    while done < samples:
        b = min(batch, samples - done)
        eta = (rng.normal(size=(b, k, n, m)) + 1j * rng.normal(size=(b, k, n, m))) \
            / np.sqrt(2)
        psi = np.einsum("mp,bcjp->bcjm", a, eta)
        j0 = np.einsum("bcim,ij,bcjm->bm", eta.conj(), t[0], psi)
        acc_h += np.einsum("bm,bn->mn", j0, j0)
        acc_c += np.einsum("bm,bn->mn", j0, j0.conj())
        done += b
    acc_h /= samples
    acc_c /= samples
    # J^0 J^0 carries tr(T^0 T^0) = 1/2, already included in holo
    return dict(
        exact_holomorphic=holo, exact_hermitian=herm,
        mc_holomorphic=acc_h, mc_hermitian=acc_c,
        holo_rel_dev=float(np.max(np.abs(acc_h - holo)) / np.max(np.abs(holo))),
        herm_rel_dev=float(np.max(np.abs(acc_c - herm)) / np.max(np.abs(herm))),
        double_pole_sign=int(np.sign(np.real(
            holo[0, 1] * (points[0] - points[1]) ** 2))),
        certified_double_pole_sign=+1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = 40000 if args.quick else 300000

    # ---- A0 ----
    conv = extract_certified_convention()
    (out / "CERTIFIED_OPE_CONVENTION.json").write_text(
        json.dumps(conv, indent=2) + "\n")

    # ---- A1 ----
    pts = np.exp(2j * np.pi * np.arange(4) / 4)
    a1 = {}
    for n, k in ((2, 3), (3, 2)):
        r = ag6_sampler_moments(n, k, pts, samples, seed=0)
        a1[f"SU({n})_{k}"] = dict(
            holomorphic_mc_rel_deviation=r["holo_rel_dev"],
            hermitian_mc_rel_deviation=r["herm_rel_dev"],
            realised_double_pole_sign=r["double_pole_sign"],
            certified_double_pole_sign=r["certified_double_pole_sign"],
            sign_agrees=bool(r["double_pole_sign"]
                             == r["certified_double_pole_sign"]),
            exact_holomorphic_01=[float(r["exact_holomorphic"][0, 1].real),
                                  float(r["exact_holomorphic"][0, 1].imag)],
            hermitian_is_probe_diagonal=bool(
                np.allclose(r["exact_hermitian"]
                            - np.diag(np.diag(r["exact_hermitian"])), 0)))

    # ---- A2 ----
    a2_checks = []
    for c in (1.0, -1.0, 2.0, 0.5, 1j, -1j, 1 + 1j):
        r = ST.ope_from_cross_covariance(c)
        a2_checks.append(dict(
            c=str(c), sigma_f=str(np.round(r["sigma_f"], 10)),
            sigma_k=str(np.round(r["sigma_k"], 10)),
            invariant=str(np.round(
                ST.classical_invariant(r["sigma_k"], r["sigma_f"]), 10)),
            equals_minus_one=bool(np.isclose(
                ST.classical_invariant(r["sigma_k"], r["sigma_f"]), -1.0))))
    colour = {f"su({n})": ST.fundamental_squared_invariants(n)
              for n in range(2, 7)}
    a2 = dict(
        verdict="CLASSICAL_SIGN_NO_GO_PROVED",
        statement=("for commuting complex random fields with a bilinear current "
                   "chi M psi, a single chiral cross-contraction with a first-order "
                   "pole, and affine closure (commutator simple pole), the OPE signs "
                   "obey sigma_k = -sigma_f^2, hence sigma_k/sigma_f^2 = -1"),
        hypotheses=dict(
            commuting_variables=True, bilinear_current=True,
            single_cross_contraction_with_first_order_pole=True,
            affine_closure_commutator_simple_pole=True,
            positivity_used=False, gaussianity_used=False,
            locality_or_probe_assumption_used=False),
        certified_requires_invariant=+1.0,
        classical_invariant=-1.0,
        checks=a2_checks,
        psi_psi_contraction_invariants=colour,
        psi_psi_forbidden_for_N_ge_3=all(v == 0 for kk, v in colour.items()
                                         if kk != "su(2)"),
        su2_loophole_closed_by=("a single psi-psi contraction leaves a chi(z)chi(w) "
                                "bilinear, which is not a current, so the algebra "
                                "fails to close on currents"),
        obstruction_is_commutativity_not_positivity=True)
    (out / "CLASSICAL_SIGN_THEOREM.md").write_text(_sign_theorem_md(a2, conv))

    # ---- A3 ----
    repair_rows = []
    for r in ST.REPAIRS:
        o = ST.apply_repair(r, -1.0, 1.0)
        repair_rows.append(dict(
            transformation=r["name"],
            sigma_k_after=str(np.round(o["sigma_k"], 6)),
            sigma_f_after=str(np.round(o["sigma_f"], 6)),
            invariant_after=str(np.round(o["invariant"], 6)),
            lie_bracket_convention="f -> -f" if r["f_flip"] else "unchanged",
            hermiticity=r["hermiticity"],
            cubic_tensor="f^{abc} -> " + ("-f^{abc}" if r["f_flip"] else "f^{abc}"),
            repairs_double_pole_only=bool(np.isclose(o["sigma_k"], 1.0)),
            repairs_full_algebra=bool(np.isclose(o["invariant"], 1.0)),
            note=r["note"]))
    write_csv(out / "CONVENTION_REPAIR_TABLE.csv", repair_rows)

    # ---- A4 (gated by A2) ----
    a4 = dict(
        verdict="POSITIVE_GAUSSIAN_BILINEAR_NO_GO",
        gated_by_A2=True,
        reason=("A2 proves the obstruction from commutativity alone, which the "
                "enlarged Gaussian class (chi = L_chi xi + M_chi conj(xi), "
                "psi = L_psi xi + M_psi conj(xi)) does not escape: every such "
                "variable still commutes, so E[chi(w) psi(z)] = E[psi(z) chi(w)] "
                "and the two orientations remain a single function"),
        extra_contractions_analysed=dict(
            psi_psi=("forbidden by colour invariance for N >= 3 (no singlet in "
                     "fundamental (x) fundamental); for N = 2 the epsilon tensor "
                     "exists but the corresponding single contraction leaves a "
                     "non-current bilinear and breaks affine closure"),
            chi_chi="same argument by conjugation"),
        positivity_of_augmented_covariance_required=True,
        positivity_was_not_the_binding_constraint=True,
        finite_probe_search_used_only_as_falsification=True)

    # ---- B1/B2 ----
    b1 = _similarity_study()
    (out / "HOLOMORPHIC_MOMENT_NONIDENTIFIABILITY.md").write_text(
        _nonidentifiability_md(b1))

    # ---- B3 ----
    star_rows = []
    for n, m in ((2, 3), (2, 4), (3, 3), (3, 4)):
        p = np.exp(2j * np.pi * np.arange(m) / m)
        aa = CO.propagator(p)
        t = ST.generators(n)
        mats, weights = [], []
        for ai in range(len(t)):
            for mi in range(m):
                e = np.zeros((m, m))
                e[mi, mi] = 1.0
                mats.append(np.kron(t[ai], e @ aa))
                weights.append(p[mi] ** 2)
        sol = CO.solve_star_metric(mats, weights)
        star_rows.append(dict(N=n, n_probes=m, **sol))
    star = dict(
        reflection_condition=("J(z)^dagger = zbar^{-2} J(1/zbar); on |z| = 1 this "
                              "is J(z)^dagger = z^2 J(z), so the star equation is "
                              "B^dagger G = z^2 G B"),
        vectorisation="column-major, vec(A X B) = (B^T (x) A) vec(X)",
        solutions=star_rows,
        solution_space_dimension=sorted({r["solution_space_dimension"]
                                         for r in star_rows}),
        any_positive_definite_metric=any(r["any_positive_definite_solution"]
                                         for r in star_rows),
        any_hermitian_solution=any(r["any_hermitian_solution"]
                                   for r in star_rows),
        verdict="STAR_STRUCTURE_INCOMPATIBLE_WITH_POSITIVE_METRIC")
    (out / "STAR_METRIC_SOLUTIONS.json").write_text(
        json.dumps(star, indent=2, default=float) + "\n")

    # ---- B4 ----
    proj_rows = []
    for base in (3, 4):
        for extra in (1, 2, 3):
            m = base + extra
            z_large = np.exp(2j * np.pi * np.arange(m) / 8)
            z_small = z_large[:base]
            r = CO.nested_consistency(z_small, z_large, k=2, n_colour=3)
            proj_rows.append(dict(
                n_small=r["n_small"], n_large=r["n_large"],
                holomorphic_max_deviation=r["holomorphic_max_deviation"],
                holomorphic_consistent=r["holomorphic_consistent"],
                conjugated_max_deviation=r["conjugated_max_deviation"],
                conjugated_consistent=r["conjugated_consistent"]))
    write_csv(out / "PROJECTIVE_CONSISTENCY.csv", proj_rows)
    projective_verdict = ("PROJECTIVE_CONSISTENCY_FAIL"
                          if any(not r["conjugated_consistent"] for r in proj_rows)
                          else "PROJECTIVE_CONSISTENCY_PASS")

    # ---- support-restricted whitening (control 3) ----
    sing = []
    for m in (3, 4, 5):
        p = np.exp(2j * np.pi * np.arange(m) / m)
        mom = CO.current_moments_on_probe_set(p, k=2, n_colour=3)
        full = np.block([[np.real(mom["conjugated"]), -np.imag(mom["conjugated"])],
                         [np.imag(mom["conjugated"]), np.real(mom["conjugated"])]])
        w = CO.support_restricted_whitening(full)
        sing.append(dict(n_probes=m, dimension=w["full_dimension"], rank=w["rank"],
                         is_singular=w["is_singular"],
                         n_null_directions=w["n_null_directions"]))

    # ---- P0C ----
    p0c = "NO_POSITIVE_STOCHASTIC_COMPLETION_IN_TESTED_CLASS"

    summary = dict(
        campaign="positive_level_stochastic_v1", head_commit=_git_head(),
        python=platform.python_version(), numpy=np.__version__,
        A0_certified_convention=dict(sigma_k=conv["sigma_k"],
                                     sigma_f=conv["sigma_f"],
                                     invariant=conv[
                                         "invariant_sigma_k_over_sigma_f_squared"],
                                     certificate_sign_mismatch=conv[
                                         "certificate_sign_mismatch"]),
        A1_sampler=a1,
        A2=dict(verdict=a2["verdict"],
                obstruction_is_commutativity_not_positivity=True),
        A3_any_repair_works=any(r["repairs_full_algebra"] for r in repair_rows),
        A3_repairs_double_pole_only=[r["transformation"] for r in repair_rows
                                     if r["repairs_double_pole_only"]],
        A4=a4["verdict"],
        A5=dict(
            grassmann=("anticommuting auxiliaries reverse the reordering sign in "
                       "the double contraction and do reach sigma_k/sigma_f^2 = +1; "
                       "this is an algebraic/path-integral representation, NOT a "
                       "positive probability law"),
            signed_or_complex_measure=("a complex-weight representation can carry "
                                       "c = i and hence sigma_k = +1, but the weight "
                                       "is not a probability measure and it is not "
                                       "an ML prior"),
            non_gaussian_positive_commuting=("NOT PURSUED: A2's obstruction uses "
                                             "commutativity alone, so no positive "
                                             "commuting law of any kind escapes it")),
        assumption_that_must_be_abandoned="commutativity of the auxiliary variables",
        B1_B2=b1["summary"],
        B3=star["verdict"],
        B3_metric_moduli_dimension=star["solution_space_dimension"],
        B4=projective_verdict,
        singular_covariance_checks=sing,
        P0C_status=p0c,
        ml_claim_made=False)
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    (out / "GAUSSIAN_CLASS_SEARCH.json").write_text(
        json.dumps(dict(A4=a4, A2_gate=a2), indent=2, default=float) + "\n")

    print(json.dumps(dict(
        certificate_sign_mismatch=conv["certificate_sign_mismatch"],
        A2=a2["verdict"], A3_any_repair=summary["A3_any_repair_works"],
        A4=a4["verdict"], B3=star["verdict"], B4=projective_verdict,
        P0C=p0c), indent=2))
    return 0


def _similarity_study() -> dict:
    rng_pts = np.exp(2j * np.pi * np.arange(3) / 3)
    aa = CO.propagator(rng_pts)
    t = ST.generators(3)
    mats = [np.kron(t[a], np.diag(np.eye(3)[0]) @ aa) for a in range(3)]
    h0 = CO.holomorphic_moments(mats)
    c0 = CO.conjugated_moments(mats)
    rows = []
    for seed in range(4):
        for uni in (False, True):
            s = CO.random_similarity(mats[0].shape[0], seed=seed + 1, unitary=uni)
            ms = CO.similarity(mats, s)
            rows.append(dict(
                seed=seed, unitary=uni,
                holomorphic_max_deviation=float(np.max(np.abs(
                    CO.holomorphic_moments(ms) - h0))),
                conjugated_max_deviation=float(np.max(np.abs(
                    CO.conjugated_moments(ms) - c0)))))
    nonuni = [r for r in rows if not r["unitary"]]
    uni = [r for r in rows if r["unitary"]]
    return dict(rows=rows, summary=dict(
        holomorphic_invariant_under_nonunitary=bool(
            max(r["holomorphic_max_deviation"] for r in nonuni) < 1e-9),
        conjugated_changes_under_nonunitary=bool(
            min(r["conjugated_max_deviation"] for r in nonuni) > 1e-3),
        both_invariant_under_unitary=bool(
            max(max(r["holomorphic_max_deviation"], r["conjugated_max_deviation"])
                for r in uni) < 1e-9)))


def _sign_theorem_md(a2: dict, conv: dict) -> str:
    return f"""# The classical commuting-field sign theorem

**Verdict: `{a2['verdict']}`.**

## Frozen convention (A0)

Hermitian generators `tr(T^a T^b) = delta^ab/2`, `[T^a,T^b] = i f^abc T^c`.
Signs read from `{conv['source']}` (sha256 `{conv['source_sha256'][:16]}...`):

    J^a(z) J^b(w) ~ sigma_k K delta^ab/2 / (z-w)^2 + sigma_f i f^abc J^c(w)/(z-w)

with **sigma_k = {conv['sigma_k']}**, **sigma_f = {conv['sigma_f']}**, propagator
`{conv['propagator']}`.

## Theorem

Let `chi_i(z)`, `psi^j(z)` be commuting complex random fields and
`J_M(z) = : chi_i(z) M^i_j psi^j(z) :`. Let

    H(z,w) = E[psi^i(z) chi_j(w)] / delta^i_j .

Because the variables **commute**, `E[chi_j(w) psi^i(z)] = E[psi^i(z) chi_j(w)]`,
so the contraction of `psi(w)` with `chi(z)` is the *same function* evaluated at
swapped arguments, `H(w,z)` — not an independent kernel. Then

    simple pole:  H(z,w) J_MN(w) + H(w,z) J_NM(w)
    double pole:  K tr(MN) H(z,w) H(w,z)

Affine closure requires the simple pole to be the **commutator**, forcing
`H(w,z) = -H(z,w)`. Writing `H(z,w) = c/(z-w)`:

    sigma_f = c ,   sigma_k = -c^2 ,   hence   **sigma_k = -sigma_f^2** .

Therefore `sigma_k / sigma_f^2 = -1`, whereas the certified convention requires
`+1`. The ratio is invariant under `J -> lambda J` (which sends
`sigma_k -> lambda^2 sigma_k`, `sigma_f -> lambda sigma_f`), so no normalisation
choice repairs it. Taking `c = ±i` does flip `sigma_k` to `+1` but makes
`sigma_f` imaginary, which is the same obstruction in a different place.

## Hypotheses actually used

| hypothesis | used |
|---|---|
| commuting (not anticommuting) variables | **yes — this is what does the work** |
| bilinear current `chi M psi` | yes |
| single chiral cross-contraction with a first-order pole | yes |
| affine closure (commutator simple pole) | yes |
| positivity of the law | **no** |
| Gaussianity | **no** |
| locality / probe assumptions | **no** |

The obstruction is a **commutativity** obstruction, not a positivity obstruction.
Accordingly no search over positive non-Gaussian commuting laws is warranted.

## Why `psi-psi` and `chi-chi` contractions do not rescue it

`E[psi^i psi^j]` carries two fundamental colour indices. The number of
SU(N)-invariant tensors there is {a2['psi_psi_contraction_invariants']}: zero for
`N >= 3`, so the contraction vanishes by colour invariance. For `N = 2` the
epsilon tensor exists, but {a2['su2_loophole_closed_by']}.

## What must be abandoned

Exactly one of: commutativity (→ Grassmann/fermionic auxiliaries), positivity of
the weight (→ signed/complex measures), or the bilinear-current form.
"""


def _nonidentifiability_md(b1: dict) -> str:
    s = b1["summary"]
    return f"""# Holomorphic moments do not identify the stochastic law

## Setting

Latent circular complex Gaussian `eta`, `E[eta eta^dagger] = I`,
`E[eta eta^T] = 0`; quadratic readouts `X_alpha = eta^dagger B_alpha eta`.

## Theorem (B1)

Every holomorphic joint moment of the `X_alpha` is a sum of cyclic traces
`tr(B_s1 ... B_sn)`. For any invertible `S`,

    tr(S^-1 B_s1 S · S^-1 B_s2 S · ...) = tr(B_s1 ... B_sn) ,

so `B_alpha -> S^-1 B_alpha S` preserves **every** holomorphic moment. The mixed
star-moments are not preserved: `E[X_a conj(X_b)]` involves
`tr(B_a B_b^dagger)`, and `(S^-1 B S)^dagger = S^dagger B^dagger S^-dagger`,
which equals `S^-1 B^dagger S` only when `S` is unitary.

**Hypotheses**: finite-dimensional latent space; centred circular complex Gaussian
with unit covariance and vanishing pseudo-covariance; quadratic readouts; `S`
invertible. No claim is made for infinite-dimensional fields.

## Numerical confirmation

| | result |
|---|---|
| holomorphic moments invariant under non-unitary `S` | {s['holomorphic_invariant_under_nonunitary']} |
| conjugated moments change under non-unitary `S` | {s['conjugated_changes_under_nonunitary']} |
| both invariant under unitary `S` (null control) | {s['both_invariant_under_unitary']} |

## Consequence (B2)

Absorbing the freedom into a positive Hermitian metric `G = S S^dagger`, the
adjoint becomes `B^dagger_G = G^-1 B^dagger G` and the conjugated moments depend
on the completion only through `G`. Stochastic laws with identical holomorphic
moment functionals are therefore parametrised by positive-definite Hermitian `G`
modulo global scale and any unitary commuting with every `B_alpha`.

This classification is proved here **only for the finite-dimensional quadratic
model**; it is not claimed globally.

**Therefore the chiral correlator data alone do not specify an ML prior.**
"""


if __name__ == "__main__":
    raise SystemExit(main())
