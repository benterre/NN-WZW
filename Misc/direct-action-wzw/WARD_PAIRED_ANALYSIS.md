# Paired finite-regulator Ward analysis

The saved current and finite-Haar Ward numerators have strong common fluctuations. Their difference should be formed on each configuration before phase reweighting. The new direct_wzw_ward_summary.py does this without recomputing derivatives or generating samples.

For the conventions of direct_wzw_su2_ward.py, define

```math
H=\sum_a(\delta_a O_a-O_a\delta_a S),\qquad
C=\sum_a(\delta_a O_a-O_a P_a),\qquad
D=C-H=\sum_aO_a(\delta_aS-P_a),
```

where $P_a$ is the separate continuum-current prediction. The analysis retains the finite-Haar numerator $H$ and the current numerator $C$. It jointly reweights $(H,C,D,Q)$, where $Q=\sum_a\delta_aO_a$ is the measured contact term. The normalized defect is

```math
R=\frac{\langle D\rangle_{\mathrm{phase}}}
        {\langle Q\rangle_{\mathrm{phase}}}.
```

Both numerator and contact denominator are recomputed in every delete-block replicate. The normalized result is accepted arithmetically only when the phase denominator and contact term are resolved, with signal-to-noise at least five. These gates do not establish a continuum Ward identity.

## Reproduced validation result

For output/direct_wzw_followup/su2_hmc_validation_k32_n8, the block-size-32 real components are:

| Source profile | Paired difference | Contact-normalized difference |
|---|---:|---:|
| broad | $0.04344418\pm0.00076758$ | $0.03281690\pm0.00058837$ |
| local | $0.05308156\pm0.00101087$ | $0.04034053\pm0.00078352$ |

Errors remain comparable at block sizes 16, 32 and 64. The real weighted-difference traces have integrated autocorrelation times 1.209 and 1.213, with effective sample sizes 6777 and 6753 out of 8192 samples. Their split $\hat R$ values are 0.9996 and 0.9997. The actual ratio influence traces are also saved in the diagnostics; their real autocorrelation times are 1.220 and 1.224. This distinguishes weighted-estimator mixing from unweighted-observable mixing.

The finite-Haar Ward means remain separately available: broad $0.02032\pm0.01577$ and local $0.02401\pm0.01711$ for their real components at block size 32. Their uncertainty is much larger than the uncertainty of the paired difference. A resolved paired defect is therefore a finite-regulator difference between the two current constructions. It is not evidence that the exact finite-Haar identity itself fails.

The next comparison should vary the existing triangle quadrature and mesh spacing under fixed physical source profiles. It can separate quadrature error from interpolation and derivative effects. The saved paired analysis alone cannot identify which of these generates the roughly 3–4% contact-normalized defect.

Run after the corresponding ward_samples.npz has been created:

```powershell
python -m unittest test_direct_wzw_ward_summary -v
python direct_wzw_ward_summary.py output/direct_wzw_followup/su2_hmc_validation_k32_n8
```

The default destination is ward_paired_analysis inside the selected ensemble directory. Existing output is preserved. To repeat the analysis with a new configuration, pass an unused --output directory. The default block sizes are 16, 32 and 64; they must divide each chain length.

Three tests pass. A synthetic example gives both Ward numerators a large correlated fluctuation while their difference is proportional to a fluctuating contact term. The paired estimator cancels the common noise and the joint normalized ratio has zero error to roundoff. A second test rejects a zero contact denominator while retaining a valid unnormalized difference. The third checks the exact bytes and hash of a persisted protocol on Windows.

The final provenance audit found that the first writer hashed LF text but Windows wrote CRLF bytes. This affected the protocol byte hash, not the observables. The writer now saves exact UTF-8 LF bytes. The analysis was repeated in the new ward_paired_analysis_lf_v2 directory; every saved numerical array is identical to the original, and its byte hash passes. The original directory is retained with the newline defect recorded in output/direct_wzw_followup/ward_checkpoint_audit.json.

## Proposed translation Ward calibration

This is a derivation and experiment proposal, not an implemented stress normalization.

Begin with a smooth displacement field supported strictly inside the planar patch. Its induced change of the nodal group field defines a vector field $X$ on the finite NN parameter space. Write the positive coordinate measure as $d\rho$. Ordinary integration by parts gives

```math
\left\langle XO+O\,\operatorname{div}_{\rho}X
-O\,XS\right\rangle=0.
```

The measure divergence must be included. A linear parameter translation is not automatically a physical worldsheet translation after the group map and Haar pullback. The full complex action must enter $XS$. Differentiate metric sources at fixed nodal group fields; differentiating a metric-dependent whitening basis at fixed weights is a different variation and requires its Jacobian terms.

First test this finite identity directly. Separately compare the action variation with the integral of the existing metric stress against the displacement gradient, including the trace and both tensor components. Their difference is a regulator diagnostic, just as the paired current difference above is. This avoids assuming holomorphicity before it is tested.

For a displacement constant near one insertion, the contact term is its spatial derivative. A contour form then tests whether the stress generates that translation. In a continuum planar holomorphic limit, the desired relation has the form

```math
\frac{1}{2\pi i}\oint_{w}dz\,
\langle T(z)\,g(w)\,\mathcal O_{\mathrm{outside}}\rangle
=\partial_w\langle g(w)\,\mathcal O_{\mathrm{outside}}\rangle.
```

The second insertion or exterior observable should be fixed independently, so the derivative is nonzero and measurable. A regulated contour must stay several derivative footprints away from all insertions and the outer boundary. At finite cutoff, start with the full real stress-flux Ward relation, then measure the unwanted trace and antiholomorphic contributions before using the holomorphic contour equation.

This contact normalization uses translation action on the directly represented field. It needs no exact conformal weight, current level, Sugawara coefficient or central charge. If a multiplicative stress normalization is determined from it, freeze that procedure on exploratory ensembles and validate it on independent displacement profiles, contours and ensembles. A subsequent connected $TT$ fit is then a separate test, rather than the calibration input.
