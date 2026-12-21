# Phase 2f protocol — charged finite-resource CAR training

Every number below was fixed before any training run and none was changed after
seeing results.  No success threshold was preregistered *after* looking at the
data, and none was invented afterwards either: the improvement criterion below
was written down with the rest of the protocol.

## Target

The physical target is the exact affine-sewn block certified in Phase 2e
(`AFFINE_SEWN_SU2_3_BLOCK_CERTIFIED`, `AFFINE_SEWN_SU3_2_BLOCK_CERTIFIED`),
truncated at the reference descendant cutoff and read out through the same
regularised contraction as the compressed model, so that every arm is compared
against one common target.  See `compression_definition.md`.

## Preregistered parameters

| parameter | value |
|---|---|
| reference window `W` | 4, so `L_ref = 48` |
| descendant cutoff `N_ref` | 3 (su(2)_3), 2 (su(3)_2) |
| ranks `(m_-, m_+)` | su(2)_3: `(6,6)`, `(8,6)`; su(3)_2: `(6,6)` |
| readout regularisation `TAU_READOUT` | `1e-2` (see below) |
| reference module rank threshold | `1e-9` (frozen Phase 2e value) |
| optimiser | Adam, `lr = 0.03`, gradient clip 10 |
| steps | 250 (all arms), 250 for the oracle |
| seeds | `[0, 1, 2]`; oracle `[0, 1, 2]` |
| restart budget | seed 0 starts exactly at Hardy; other seeds are perturbed by Frobenius norm `0.2`, matched across arms |
| O9 hidden width | 32 |
| chart | real Grassmannian (every reference symbol is real) |

`TAU_READOUT` is the only parameter that was chosen by a scan, and the scan was
run and recorded *before* any arm was trained: `{1e-8, 1e-6, 1e-4, 1e-2}`, taking
the smallest value for which the readout is Lipschitz in `theta` and the T3
gauge-null certificate holds to machine precision.  At `1e-8..1e-4` the readout
is singular at the canonical Hardy point (block error `~ eps^-2`), which is a
property of the Moore-Penrose contraction there, not of any particular arm.

## Split (T4)

Reused verbatim from the frozen Phase 2 blocked cross-ratio protocol
(`campaigns/phase2_test1_common_observable_v1/cross_ratio_protocol.json`):
interval `[0.1, 0.9]`, 161 nodes, five contiguous blocks.

* train: blocks 0, 1, 3 — `[0.10, 0.26]`, `[0.26, 0.42]`, `[0.58, 0.74]`
* held out: blocks 2, 4 — `[0.42, 0.58]`, `[0.74, 0.90]`

Complete contiguous intervals; no neighbouring `x` values are split; no interval
was changed after seeing any training behaviour.  Only training-block values ever
enter the loss.

## Metric (T5)

The frozen singlet basis of the Test One KZ systems is orthonormal in the
orthonormal external product basis, so the induced Hermitian channel metric is
the identity.  It is fixed before training and the outputs are **not** whitened
against the target data.  Reported separately: metric-aware complex block error,
projective fidelity, amplitude error, phase error.

## Arms (T6)

| arm | description |
|---|---|
| A | canonical Hardy truncation, no training |
| B | random Grassmann isometries, same rank budget |
| C | direct Grassmann optimisation of `Q` (the non-neural adaptive baseline) |
| D | O9 neural parameter training — MLP emits `B`, `Q = exp([[0,-B^T],[B,0]])[:, :m]` |
| E | geometry-assisted O9: fit the O9 output to the direct optimum, then continue in O9 parameters |
| F | `EQUATION_INFORMED` — optional and secondary; **NOT_RUN** in this campaign, and never merged with the supervised arms |

## Oracles (T7)

* `GLOBAL_ORACLE`: direct Grassmann optimised on the **full** domain.  An upper
  bound on what rank `m` can represent.  Never described as learned.
* `TRAIN_ONLY_GRASSMANN`: direct Grassmann optimised on the training blocks only.

## Improvement criterion (fixed in advance)

An arm "learns" if its held-out error is below `0.9 x` the Hardy held-out error
at the same rank.  `eta_learn = (E_Hardy - E_trained) / (E_Hardy - E_oracle)` is
reported whenever the denominator is positive, together with the raw errors.

## Stop conditions

* No output adapter is ever introduced; the only trainable object is `Q_theta`.
* Nothing upstream (Phase 1, AG6, Phase 2a-2e, Phase 4, RealData) is modified.
* The 33-60% partial-cost claim is not revived; cost is reported as complete
  setup/query accounting or not claimed at all.
