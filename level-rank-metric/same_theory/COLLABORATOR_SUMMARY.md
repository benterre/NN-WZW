# Same-theory WZW comparison: collaborator handoff

16 September 2026. CPU only. Full derivations, assumptions, figures and evidence are in [REPORT.md](REPORT.md); commands are in [REPRODUCING.md](REPRODUCING.md).

We now compare direct **$SU(2)_3$ Wakimoto (A)** with an actual **$SU(6)_1$ Wakimoto parent whose $SU(3)_2$ commutant supplies the physical sector (B)**. B is fully implemented with five bosons and fifteen first-order pairs. CAR/Fock remains an independently labelled current reference. The denominator and coset stress come from the same parent.

The exact-current comparison succeeds. The fixed 104-real-entry current/stress bank has A/B distance $3.86\times10^{-14}$, using absolute normalization and the same physical map. The measured central charges are 5 for the parent, 3.2 for the denominator and 1.8 for the coset. Physical and denominator current OPEs commute. Common descendant Gram dimensions/ranks through grades one to four are 3/3, 9/9, 22/22 and **51/42**. Grade-four A/B entries differ by at most $1.42\times10^{-13}$, and the expected vacuum null decouples. The stress equality holds in the simple physical quotient; an unreduced auxiliary polynomial difference remains and must not be called identically zero in Fock space.

A follows the normalized independent-sector Fourier law and quantum stress in the newer Wakimoto source. This corrects, rather than silently reuses, the older raw normalization/commuting stress expression. The older and newer sources are preserved as text, with hashes. Neither was imported, so their accelerator setup was never executed.

The distance has a stronger negative control than reversing all currents. Using the existing parent bosons, form three Gaussian currents $G^a$ orthogonal in two-point covariance to the physical currents $J^a$, with the same two-point normalization. For mixing angle $\alpha$, use

```math
J_\alpha^a=\cos\alpha\,J^a+\sin\alpha\,G^a.
```

All nine current two-point entries remain correct. At $\alpha=0.1$, the full distance is 0.01465; mixed-third and fourth-sector distances are 0.01582 and 0.02402. The resulting three currents fail affine closure. An invertible constant basis change preserves closure, so this example cannot be repaired as a mere convention change. Mixed higher data add physical discrimination after covariance matching.

The response geometry is measured from actual ensemble expectations. Each boson/ghost-pair covariance has a log scale $\eta_s$, bounded by 0.3 in absolute value; current coefficients and quantized level stay fixed. A has two such parameters and B twenty. With $m$ the common realified data, $W$ its fixed positive metric, $D=\partial m/\partial\eta$ and $M$ the declared parameter metric, the measured learning operator is

```math
H=W^{1/2}DM^{-1}D^TW^{1/2}.
```

At the exact theory, the observable ranks are **2 and 8**, with A's range contained in B's. B has extra observable calibration directions and much slower nonzero modes. These are departures from the exact affine theory, not continuous WZW moduli. Raw Euclidean kernels change under an exact coordinate rescaling even though the function law is unchanged; transporting $M$ restores kernel agreement below $8\times10^{-17}$ and finite trajectory agreement below $4.1\times10^{-14}$. Shrinking-perturbation tests verify the predicted local rates; finite trajectories exhibit measurable kernel drift.

Training exposed a useful failure. Small held-out RMS errors did not ensure correct stress-current Ward behavior. Even at damping length $\epsilon=0.000125$, raw trained models had tighter $TJJ$ Ward residuals of 6.15% (A) and 48.7% (B). The executed repair uses the fixed two-resolution estimator

```math
m_{\rm ext}(\eta,\epsilon)=2m(\eta,\epsilon/2)-m(\eta,\epsilon).
```

It cancels leading cutoff bias without fitting an output correction. Both terms are computed from the actual fields. It is a signed estimator, **not a new positive sampling law**. Training must use this estimator throughout; applying it only after a raw-cutoff fit can undo the fit's compensation.

With four fresh matched starting-error scales, bounded covariance training and a fixed $10^{-6}\|\eta\|^2$ penalty, the corrected estimator gives:

| Worst over four starts | A direct | B parent |
|---|---:|---:|
| New-position relative error | $3.575\times10^{-7}$ | $3.151\times10^{-6}$ |
| Entirely excluded component relative error | $4.855\times10^{-7}$ | $3.606\times10^{-6}$ |
| Maximum $TJJ$ Ward error at separation 0.012 | **0.0352%** | **0.315%** |

All pass the declared 1% joint criterion. Final positions, tighter Ward probes and nine additional components were excluded from fitting. Historical `PhysicalModel.test` overlaps calibration by three complex entries; it is a discovery holdout only. The final conclusion uses the independent checks, and a new interface attribute excludes this overlap after calibration is used. Repeated seeds vary the common scalar initial error, not arbitrary high-dimensional initial directions.

A further confirmation froze and hashed the protocol and all source before evaluation, then used four new seeds, random parameter directions, new insertion points and Ward separations down to 0.011. All eight additional fits passed without retuning: worst new-bank errors were $2.374\times10^{-7}$ (A) and $2.101\times10^{-6}$ (B), and worst $TJJ$ residuals were **0.0455%** and **0.408%**. This extends the initial-condition check beyond the earlier common scalar direction. Evidence is in [frozen_confirmation](results/frozen_confirmation).

The complete selected CPU task—construction, same-parent normal ordering, contraction compilation, initialization, training, 1,000 banks and one fresh bank—takes **0.349 s for A versus 1.087 s for B**, a factor **3.12**. Across three fresh sequential workers the ranges are 0.346–0.352 s and 1.081–1.093 s. Including interpreter startup: 1.100 versus 1.849 s. Numerical diagram storage is 20,320 versus 1,042,816 bytes; whole-process peaks, including libraries/caches, average 79.6 versus 103.1 MB. This is a task-specific advantage of the tested direct implementation, not an optimality theorem or a saving implied by level-rank duality.

Finite neural sampling remains a separate limitation. The actual conditional Fourier Cartan estimator was run at widths 32, 128 and 512 with 4,096 independent feature ensembles per case. At width 512, its real standard errors are 1.20 (A) and 3.14 (B), too large for the deterministic accuracy claim. An angular U-statistic reduces these to 0.178 and 0.468 but changes the target from the finite-width law to its Gaussian limit. We derived the exact repeated-feature $1/w$ bias, including a finite-width dependence on the sum of insertion positions, and checked it independently to $3.13\times10^{-13}$. No closed CAR higher-moment campaign was rerun.

The current-sector work is complete within these declared limits. It demonstrates equal limiting physical observables alongside different approximation ranges, conditioning, variance and implementation cost. It does not demonstrate end-to-end finite-neural learning over the full bank, an all-grade numerical quotient construction or universal architecture superiority.

Your newer affine-sewing report was read and supersedes the earlier finite local-wedge obstruction. It reports successful independently sewn KZ checks after the transpose correction, while frozen-pairing/monodromy validation remains pending in that report. Its implementation was not found in the supplied files or fetched integration branch (`b97ae7a`), so those results have not been independently reproduced here. The exact missing input is the newer affine module/Gram/Ward/$L_0$ source and frozen objects. Before charged neural training, a differentiable map from an approximate field law or learned projector through that sewing construction is still needed; no bridge should be refitted from target block values.

All **25** final scientific and offline progress tests passed. Separate live progress completion, failure and cancellation tests verified connection, flushing and bounded shutdown. The actual new scripts also reported successfully; only the user can confirm viewer display. Historical failures and collaborator snapshots were preserved.
