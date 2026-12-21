# SU(N)_K cominimal level-rank closure audit

This audit uses the standard SU(N)_K level-rank closure route through
simple-current/cominimal equivalence classes. It reuses the validated
Kac-Peterson S-matrix and Verlinde fusion backend read-only; it does not
construct or assume a U(N)_K resolved extension.

## Orbit fusion convention

For source cominimal orbits `[lambda]`, `[mu]`, `[nu]`, the compared
multiplicity is

```text
M([lambda],[mu];[nu]) = sum_{x in [lambda], y in [mu], z in [nu]} N_xy^z / (|[lambda]| |[mu]|).
```

This aggregate convention is used consistently on both sides.

The transpose/canonicalization metadata keeps two corrections separate:
`full_column_correction` counts full dual-rank columns removed from the
transposed Young diagram, while `correction_power_r` is the discovered
dual simple-current power carrying the canonical dual-orbit representative
to the mapped representative.

## Pair summary

| pair | simple current | orbit sizes | map well-defined | map bijective | qdim max err | fusion max err | controls | final label |
|---|---|---|---|---|---:|---:|---|---|
| SU(3)_2 <-> SU(2)_3 | (2, 0) / (3,) | [3, 3] -> [2, 2] | True | True | 6.661e-16 | 0.000e+00 | naive=FAIL_AS_EXPECTED, wrong_dual_class=FAIL_AS_EXPECTED, fake_generator=FAIL_AS_EXPECTED, no_quotient=FAIL_AS_EXPECTED, random_rep=FAIL_AS_EXPECTED | **SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED** |
| SU(4)_2 <-> SU(2)_4 | (2, 0, 0) / (4,) | [4, 4, 2] -> [2, 2, 1] | True | True | 4.441e-16 | 0.000e+00 | naive=FAIL_AS_EXPECTED, wrong_dual_class=FAIL_AS_EXPECTED, fake_generator=FAIL_AS_EXPECTED, no_quotient=FAIL_AS_EXPECTED, random_rep=FAIL_AS_EXPECTED | **SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED** |
| SU(5)_2 <-> SU(2)_5 | (2, 0, 0, 0) / (5,) | [5, 5, 5] -> [2, 2, 2] | True | True | 4.441e-16 | 0.000e+00 | naive=FAIL_AS_EXPECTED, wrong_dual_class=FAIL_AS_EXPECTED, fake_generator=FAIL_AS_EXPECTED, no_quotient=FAIL_AS_EXPECTED, random_rep=FAIL_AS_EXPECTED | **SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED** |
| SU(4)_3 <-> SU(3)_4 | (3, 0, 0) / (4, 0) | [4, 4, 4, 4, 4] -> [3, 3, 3, 3, 3] | True | True | 2.220e-15 | 0.000e+00 | naive=FAIL_AS_EXPECTED, wrong_dual_class=FAIL_AS_EXPECTED, fake_generator=FAIL_AS_EXPECTED, no_quotient=FAIL_AS_EXPECTED, random_rep=FAIL_AS_EXPECTED | **SUN_LEVEL_RANK_COMINIMAL_FUSION_CERTIFIED** |

## Modular data

Quantum dimensions are preserved by orbit. The optional absolute S-matrix
check verifies `|S_SU(N)_K| = sqrt(K/N) |S_SU(K)_N|` on orbit
representatives. Conformal-weight/twist phases are not used as a blocking
criterion in this bounded audit because the cominimal quotient introduces
known simple-current shifts.

## Negative controls

The audit requires the following controls to fail: naive transpose without
J-correction, wrong dual orbit/class shift, non-simple-current fake
generator, no orbit quotient, and randomized representative choice
without correction. In the detail CSV, `control_status=FAIL_AS_EXPECTED`
records the mathematical failure of the control, while
`audit_status=PASS_CONTROL_DISCRIMINATES` records that the audit
successfully detected that failure.

Overall certification: **YES**.
