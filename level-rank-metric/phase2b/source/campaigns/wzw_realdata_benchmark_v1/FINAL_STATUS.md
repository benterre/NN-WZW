# RealData v1 — final status

Charge-Kondo real-data campaign on Iftikhar et al., *Science* **360**, 1315
(2018). **Closed.** This document separates code/execution status from
scientific interpretation; they are not the same thing and a PASS in the first
column implies nothing about the second.

## Execution status (code, protocol, reproducibility)

| gate | execution | what it established procedurally |
|---|---|---|
| D0 acquisition | PASS | both archives acquired, hash-pinned, 142 files inventoried |
| D1 reconstruction | PASS | published panels regenerated bit-exactly, no transcription, no digitisation |
| W0A certification | PASS | SU(2)_2 certified on all 8 gates with the frozen generic machinery |
| W1A | PASS | matched information, no leakage, all 100 cells complete |
| W1B | PASS | theory frozen before targets, 120 cells complete |
| T1 | PASS | no ML, no `T_K`, theory fixed points from cited sources |
| W2 | PASS | theory frozen before targets, 30 cells, unique Fig. 6 grid |
| W2R | PASS | determinism migrated, identifiability and robustness audited |

## Primary scientific claim

> Near the three-channel Kondo critical manifold, a relevant power-law scaling
> coordinate improves conductance-flow extrapolation relative to generic,
> global-symmetry and sign-flipped controls. The empirically preferred exponent
> is locally approximately 0.3–0.4 and is compatible with the SU(3)_2
> channel-sector prediction y = 2/5. The advantage disappears and reverses away
> from the critical manifold. The present data do not robustly distinguish
> y = 2/5 from the SU(2)_3 wrong-sector value y = 3/5 under local-only training.

Frozen W2 verdict: **`CHANNEL_WZW_SIGNAL_LOCAL`**.
W2R qualifiers: **`EXPONENT_LOCALLY_IDENTIFIED`**, **`LOCAL_SIGNAL_SENSITIVE`**.

## Explicit non-claims

1. **No identification of the full SU(3)_2 current algebra from experiment.**
   One scalar exponent was tested. Nothing here identifies the algebra, its
   fusion rules, its primaries, or any structure beyond a single anomalous
   dimension entering one scaling coordinate.
2. **No unique experimental determination of y = 2/5.** The bootstrap optimum is
   0.30–0.35 with 2/5 inside the interval but above the point estimate, and 3/5
   is not excluded under local-only training.
3. **No device-population or generalisation claim.** All 210 units are tunings
   of one physical device. Every confidence interval quantifies tuning-grid
   robustness only. See `w2r/R5_statistical_language.md`.
4. **No global Fig. 6 performance advantage.** Pooled over the grid the WZW
   representation is *worse* than generic (+0.013) and worse than a
   per-configuration warm-mean baseline (0.219 vs 0.161). The result is local by
   construction and by measurement.
5. **No successful static-affine-descriptor result from W1A.** The stable
   interpretation is a null at matched capacity; with only two levels present,
   all structured representations span one linear function class.
6. **No resolved 2CK asymptotic exponent.** W1B found α₂ = 1 significantly worse
   than 1/2; T1's cold window gave 0.690 [0.577, 0.813], excluding *both*
   candidates. The 2CK approach law is unresolved by these data.
7. **No independent experimental replication yet.** One dataset, one device, one
   cooldown. See `FUTURE_REPLICATION.md`.

## Retired result

The frozen W2 **exact-diagonal** performance effect (the largest single number
in W2, −0.025 vs `GENERIC`) is **retired as direct WZW evidence**. On the
diagonal `delta_tau = 0`, so the scaling coordinate `u = delta_tau · t^{-y}`
vanishes and all six representations present *bit-identical* design vectors
(verified, max difference 0.0). Any diagonal difference reflects coefficients
fitted on off-diagonal training configurations, not nonzero WZW features.

It remains in the historical tables `w2/w2_effects.csv` and `w2/w2_results.json`
for provenance, and must not be quoted as a headline direct-feature effect.

## Load-bearing evidence that survives every audit

* The near-critical advantage over `GENERIC`, `GLOBAL_SYMMETRY` and
  `EXPONENT_SCRAMBLED` survives local-only training (3 of 4 cells each).
* `R(y)` has a clear interior minimum near criticality and is monotone in the
  far band, where no scaling coordinate helps at all.
* The advantage decays monotonically with distance from the manifold and
  reverses far away — the signature required of a genuine critical-scaling
  effect rather than a generic capacity gain.
* W1B's 3CK support for the affine leading-irrelevant exponent is stable under
  deterministic folds (12/12 cells).

## Known weakness

The wrong-**sector** control (`SPIN_WZW_WRONG_SECTOR`, y = 3/5) is beaten in
frozen W2 but **not** under local-only training (0 of 4 cells). That contrast in
W2 was carried by the 146 far configurations. What survives is that *some*
relevant scaling coordinate near 0.3–0.4 helps near criticality — not that the
SU(3)_2 value specifically does.
