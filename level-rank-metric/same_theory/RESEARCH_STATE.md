# Same observable WZW comparison — current-sector study completed

Date: 2026-09-16. CPU only; no accelerator queried or initialized.

The active attached refocus request is implemented for direct SU(2)_3 Wakimoto A and the physical SU(2)_3 commutant of an actual full SU(6)_1 Wakimoto parent B. The denominator is from the same parent. Existing CAR loops are an independent current reference. See REPORT.md and COLLABORATOR_SUMMARY.md for scientific claims and limitations.

Completed evidence:

- Exact fixed-bank A/B distance 3.8602e-14; same-parent coset central charge 1.8; physical/denominator OPE commute. Common grade-four Gram dimension/rank 51/42 and null decoupling. Auxiliary stress equality is only claimed in the physical quotient.
- Wrong derivative, background, contraction and composite controls change the measured data. A new same-parent covariance-matched mixture fails affine closure and has nonzero mixed higher data; an earlier orientation control is correctly labelled a fixed-map convention test.
- Actual log covariance response has exact-point ranks A=2, B=8 with A range contained in B. Transported coordinate kernels and trajectories agree; untransported Euclidean ones differ. Local rate predictions were checked against actual gradient trajectories.
- Unguarded overshoot, constrained stalls, coarse-cutoff overfitting and stress Ward failures are retained. Bounded local fitting and a fixed two-resolution cutoff estimator were executed as repairs.
- Final corrected-estimator training at epsilon=.000125: fresh relative errors 3.575e-7 and 3.151e-6; excluded-component errors 4.855e-7 and 3.606e-6; tighter TJJ Ward errors 0.0352% and 0.315%. Four matched scalar initial scales were checked. These are deterministic ensemble calibration results, not full finite-neural training.
- Prospectively hashed final confirmation: four new seeds with random parameter directions and new configurations; all eight fits pass without retuning. Maximum closer TJJ Ward errors are 0.0455% and 0.408%. See results/frozen_confirmation.
- Matched complete current task: mean 0.348965 s A versus 1.087282 s B, excluding interpreter startup. No optimality theorem. Finite-width conditional Fourier Cartan sampling and its exact 1/width correction are separately documented and remain noisy.
- Final suite: 15 scientific/interface tests plus 10 offline progress lifecycle tests passed. Separate live complete/failure/cancellation checks connected, flushed and shut down within bounds. Actual new scripts connected and flushed; viewer display not confirmed.

Historical PhysicalModel.test is a discovery holdout with three complex calibration overlaps. The reusable heldout_after_calibration attribute excludes them; the final evidence uses further positions, tighter Ward checks and entirely excluded components. Archived result metadata was not rewritten; corrections are in results/report_figures/summary.json.

The latest collaborator sewing report supersedes the finite local-wedge obstruction, but leaves frozen pairing/monodromy checks pending. Its newer implementation was not found locally, in the supplied archive, or in fetched integration source b97ae7a. A request for its location is pending. The current sector is complete independently of this external charged dependency. Closed higher-current Monte Carlo campaigns were not rerun.

Preserve all older data and unrelated root research. This scoped work, the reports and provenance are to be committed and published to main under the user's continuing authorization. Source/result hashes and final checks are recorded in VALIDATION.json. No statement that the whole NN-WZW research program is solved is made.

## Finite-annulus and manuscript reconciliation (2026-09-16)

Completed continuation in [finite_annulus/REPORT.md](finite_annulus/REPORT.md), with the complete [convention ledger](finite_annulus/CONVENTION_LEDGER.md) and [collaborator summary](finite_annulus/COLLABORATOR_SUMMARY.md). The external manuscript was read only and hashed. Finite kernels, normal products, sharing conventions, five learning arms, larger independent neural ensembles and matched-precision CPU cost were checked. Use validation_v2 for excluded-component claims. The 3.12 deterministic timing must not be interpreted as a stochastic speedup. Earlier results are preserved with their original scope.
