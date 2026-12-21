# Parameter sharing for finite-width NN-WZW readouts

This is a new Appendix B study of W = direct SU(2)_3 and C = SU(6)_1/SU(3)_2, with the existing fixed currents, affine derivative corrections, and same-parent subtraction. S and I mean shared and independent; delta is the additive scalar phase. At fixed regulator, all independent-amplitude laws and both independent-phase/common-amplitude laws have the manuscript's complete elementary covariance (A). Common amplitudes with independent frequencies and a common phase have a different regulated covariance but the same ordered continuum current/stress sector on the declared alpha interval (B). Sharing all three scalar families collapses C's five scalar outputs to one direction and fails (C). W has only two distinct laws.

The manuscript convention SSI reduces C from 80 to 38 independent real variables per neuron, and W from 8 to 6. It minimizes frequency and phase variables while retaining independent scalar amplitudes. It is not the unique economical valid law: SIS exchanges four amplitude variables for four phases and also uses 38. No valid common-amplitude law uses fewer. Counts multiply by L.

Accuracy depends on the setting and observable. With R3 at the saved epsilon_B and alpha=.5, C's baseline TT selection RMS at L=4096 is 368.674, compared with 306.043 for III; SIS gives 368.681. Joint selection changes that ordering: SIS gives the smallest C TT error found at L=4096 and improves its reserved-pair TT error, while IIS wins at L=64,256,1024. R1 and R2 favor IIS at both checked widths, including 4096. W's frequency choices tie exactly in TT. SIS also improves C's scaled TTT error, 4.18 to 2.18, but worsens JJJ, .374 to .667. The optimized errors remain substantial; TT selection is not a general observable optimum.

The compact table uses R3 and L=4096. Every law selects its own parameters from alpha in [-1.5,1.5], epsilon_B in [0.0001,0.2]; the original 64 pairs select and the untouched reserved 16 validate. The complex fourth power is retained. These are best values found by the declared search, not certified global optima.

| Model | F / delta / a | Class | real / neuron | alpha | epsilon_B | TT selection | TT validation |
|---|---|---:|---:|---:|---:|---:|---:|
| W | S / – / – | A | 6 | 0.960938 | 0.112651 | 0.500099 | 0.611495 |
| W | I / – / – | A | 8 | 0.960938 | 0.112651 | 0.500099 | 0.611495 |
| C | S / S / I | A | 38 | 0.863281 | 0.153101 | 2.465194 | 3.064692 |
| C | S / I / S | A | 38 | 1.441406 | 0.200000 | 2.375884 | 2.296547 |
| C | S / I / I | A | 42 | 0.863281 | 0.153101 | 2.465161 | 3.064663 |
| C | I / S / S | B | 72 | 1.496094 | 0.200000 | 2.622805 | 2.578359 |
| C | I / S / I | A | 76 | 0.894531 | 0.150100 | 2.434531 | 3.063588 |
| C | I / I / S | A | 76 | 0.890625 | 0.144274 | 2.385770 | 2.970813 |
| C | I / I / I | A | 80 | 0.890625 | 0.144274 | 2.387012 | 2.971783 |
| C | S / S / S | C | 34 | – | – | excluded: rank loss | – |

## Covariance mechanism and scope

Write $I_{\alpha}=\int R(p)p^{2\alpha-1}dp$ and $M_{\alpha}(z)=\int R(p)p^{\alpha-1}J_0(2p|z|)dp$, with both saved annulus endpoints. For different scalar species the mixed undifferentiated kernel is zero if amplitudes or phases are independent. With common amplitudes, frequencies and phases it equals the diagonal scalar kernel; the scalar outputs themselves are identical. With common amplitudes and phases but independent frequencies it is

```math
K_{AB}(z,w)=2 M_{\alpha}(z)M_{\alpha}(w)/I_{\alpha},\qquad A\ne B.
```

All differentiated kernels follow by differentiating both factors. In particular $\langle\partial\phi^A\partial\phi^B\rangle=2M'_\alpha(z)M'_\alpha(w)/I_\alpha$. In the compiler variable $s=-i\partial\phi$ this has the opposite sign. It is not a Kronecker-delta contraction, and odd counts in an individual scalar species survive the common-amplitude Gaussian integral.

For R3 after annulus removal, $I_\alpha=2K_{2\alpha}(2\epsilon_B)$ diverges as epsilon_B tends to zero. For generic nonzero insertion positions, differentiated M has a finite Abel limit throughout [-1.5,1.5]; consequently the mixed gradient/gradient kernels vanish. Thus the regulated Gaussian limit of ISS depends on alpha, while its required ordered continuum limit does not. At alpha=0 convergence is logarithmic. Undifferentiated scalar constants and additive one-insertion terms are a separate infrared zero-mode issue; independence of full undifferentiated scalar fields is not claimed.

The diagonal differentiated scalar kernel, beta-gamma and reversed ghost kernels are unchanged. Ghost cross-pair, beta-beta, gamma-gamma, and scalar-gradient/ghost covariances vanish. Full joint matrices, including first further holomorphic derivatives and coincident values, are saved. ISS has nonzero coincident mixed scalar contractions at fixed regulator. The prescribed full-ensemble elementary Wick ordering subtracts them; it does not discard the fluctuating same-insertion conditional contractions. The fixed affine coefficients and parent subtraction are retained.

The Gaussian limit follows from the multivariate finite-regulator central limit theorem and the fixed polynomial readouts, after the normal-order subtraction. The numerical paths test TT, all three diagonal JJ, TJ3, J1J2, J1J2J3 and TTT at two generic configurations. They use L=infinity analytically; at each epsilon compare (p_minus=epsilon/100,p_plus=60/epsilon) with (epsilon/200,80/epsilon), and orders 24/40, before decreasing epsilon. They do not shrink epsilon at fixed p_plus=1000. The negative control SSS remains far from the target. No full primary-field, screening or nonchiral WZW construction follows.

| epsilon_B | C law, alpha=0 | TT | J1J1 | J3J3 | J1J2J3 | TTT |
|---|---|---:|---:|---:|---:|---:|
| 0.08 | SSI | 0.96435 | 0.039064 | 0.92463 | 0.38327 | 2.9326 |
| 0.08 | ISS | 2.2707 | 0.039064 | 5.1193 | 2.8263 | 8.0626 |
| 0.08 | SSS | 9.5201 | 0.039064 | 13.176 | 8.6076 | 7.9129 |
| 0.02 | SSI | 0.31016 | 0.019478 | 0.2977 | 0.15337 | 1.1151 |
| 0.02 | ISS | 1.2445 | 0.019478 | 3.4793 | 2.2478 | 4.9769 |
| 0.02 | SSS | 9.7905 | 0.019478 | 13.902 | 10.484 | 5.5478 |
| 0.005 | SSI | 0.083476 | 0.0057188 | 0.08006 | 0.043253 | 0.31452 |
| 0.005 | ISS | 0.76861 | 0.0057188 | 2.4766 | 1.6682 | 3.2425 |
| 0.005 | SSS | 9.7896 | 0.0057188 | 14.043 | 10.975 | 4.297 |
| 0.001 | SSI | 0.017056 | 0.0011997 | 0.016377 | 0.0089563 | 0.065113 |
| 0.001 | ISS | 0.52854 | 0.0011997 | 1.835 | 1.2515 | 2.3536 |
| 0.001 | SSS | 9.7824 | 0.0011997 | 14.076 | 11.107 | 3.894 |

Entries use the maximum over the two saved configurations of the existing engineering-scaled absolute error divided by sqrt(2); different observables are not combined. The complete alpha/endpoints/order records and complex values are in continuum_checks.json and continuum_values.npz. Category A covariance equality is an exact identity, rather than an inference from these few positions. The category B limit is analytically established under the stated position/alpha assumptions and numerically supported, with its slow alpha=0 convergence visible.

## Finite-width calculation and selection

The existing exact rational current circuits, Gaussian elimination, pair-index partitions, finite-endpoint radial quadrature and inverse-width polynomials are reused. Scalar phase, frequency and amplitude controls are separate. Common scalar amplitudes are integrated as one Gaussian family; scalar normalization radicals remain explicit. Phase charges are constrained in the selected additive-phase pools and angular integrals in the selected frequency pools. Beta and gamma in one pair always keep their original coupled b,c amplitudes and frequency. Different neuron indices remain independent. Exact exchangeable-pool relabelling reduces the three-point storage without deleting any terms.

All repeated-neuron terms are retained. The original primary and validation coordinates are loaded from surviving protocol JSON, checked against the archived byte hashes, and saved with their original identities in positions.npz. No point regeneration or separation cut occurs. Three separated three-point configurations are explicitly saved before evaluation. All new results live in sharing-choices-20261031-v1; prior campaigns and the manuscript are preserved.

The common initial grid has 13 alpha nodes and 13 positive logarithmic epsilon nodes, plus the matched manuscript epsilon and the zero boundary. Three pooled local 5-by-5 refinements resolve alpha to 0.00390625 and log(epsilon) to about 0.00990; candidates are evaluated for every law and all selected widths. Boundary minima and numerical ties are recorded. Selected settings are checked at quadrature orders 24 and 40, and frozen files are hash-checked before and after validation. No auxiliary observable is retuned. The zero-epsilon boundary is a finite-annulus check and is not a continuum test.

At matched R3 epsilon_B=0.019802957858766932 and L=4096, the TT selection errors are:

| Model | law | alpha=0 | alpha=.5 | alpha=1 |
|---|---|---:|---:|---:|
| W | S–– | 90.9945 | 28.9713 | 57.0477 |
| W | I–– | 90.9945 | 28.9713 | 57.0477 |
| C | SSI | 1136.88 | 368.674 | 732.263 |
| C | SIS | 1136.88 | 368.681 | 732.672 |
| C | SII | 1136.88 | 368.674 | 732.263 |
| C | ISS | 1096.61 | 441.612 | 739.067 |
| C | ISI | 1006.39 | 351.24 | 650.173 |
| C | IIS | 961.171 | 306.043 | 605.899 |
| C | III | 961.171 | 306.043 | 605.898 |

| Regulator | L | smallest C TT law found | TT selection | TT validation |
|---|---:|---|---:|---:|
| R1 | 256 | IIS | 6.420056 | 13.558448 |
| R1 | 4096 | IIS | 1.117611 | 1.186553 |
| R2 | 256 | IIS | 6.314128 | 13.258493 |
| R2 | 4096 | IIS | 1.285548 | 1.587264 |
| R3 | 64 | IIS | 22.970579 | 49.593692 |
| R3 | 256 | IIS | 6.035837 | 12.201189 |
| R3 | 1024 | IIS | 2.848288 | 3.737474 |
| R3 | 4096 | SIS | 2.375884 | 2.296547 |

The maximum selected TT dimensionless order-24/order-40 change is 1.9e-11. This is empirical integration sensitivity, not a rigorous bound. Search resolution is separate from quadrature sensitivity. Selected, matched and all auxiliary errors are in selected_all.csv, matched_all.csv, auxiliary_all.csv and three_all.csv. The full per-position predictions/references and coefficient banks are retained. Exact W TT equality does not make its two frequency laws identical for other observables. The competing coarse basins and their pooled local refinements are recorded in search_basin_audit.json. zero_boundary_checks.json separately refines alpha at epsilon=0 with orders 24/40; the best zero-boundary error exceeds 1.9 million, so it does not compete with any selected minimum.

At the frozen R3,L=4096 TT-selected settings, the auxiliary errors are:

| Model | law | J1J1 validation | J3J3 validation | TJ3 validation | TTT, 3 configurations | J1J2J3, 3 configurations |
|---|---|---:|---:|---:|---:|---:|
| W | S–– | 0.251142 | 0.145204 | 0.149591 | 0.50593 | 0.304828 |
| W | I–– | 0.251142 | 0.145204 | 0.149591 | 0.530955 | 0.318889 |
| C | SSI | 0.89837 | 1.46662 | 1.55116 | 4.17902 | 0.373716 |
| C | SIS | 0.639888 | 1.01882 | 1.55476 | 2.17524 | 0.667145 |
| C | III | 0.167647 | 1.42029 | 1.50958 | 3.40883 | 0.326427 |

Every column uses its own existing complex coordinate rescaling and is reported separately; zero continuum references are never used as divisors. SIS's TT/TTT improvement is therefore accompanied by a current trade-off. Off-diagonal J1J2 is also checked: at these settings C's scaled validation error is .87227 for SSI, .625094 for SIS and .00450228 for III. J1J3 and J2J3 remain exact zeros in these readouts. The different W three-point errors explicitly distinguish its TT-tied frequency laws.

For C at R3,L=4096 the baseline Gaussian continuum-bias RMS at its selected regulator is 2.3557, and its finite-width departure from that Gaussian mean is 1.05032; the total error is 2.46519. For SIS these are 2.6459, 1.83875, and 2.37588. These norms do not add: the complex contributions can cancel. A lower total error is therefore not evidence of a uniformly smaller finite-width correction.

The old scalar-phase TT identity was translated and checked on the direct SU(6)_1 parent quadratic stress, with s=5:

```math
\Delta\langle TT\rangle=\frac{s(s-1)I_\alpha}{2L}e^{-4i\arg(z-w)}
\int R(p)p^{3-2\alpha}J_4(4p|z-w|)\,dp.
```

Its maximum checked relative discrepancy (scaled by max(1,|prediction|)) is 2.33e-15. It is not substituted for the complete C stress correction. Baseline TT, J3J3, J1J2J3 and TTT also agree with the retained independent quadrature implementation at three finite-annulus settings; the maximum engineering-scaled discrepancy is 2.83e-12. Literal angular/phase feature integration and explicit L=1,2 neuron assignments test all eight scalar laws, including common amplitudes. These deterministic checks have no statistical sampling uncertainty; no raw-network sampling campaign is used.

## Independent variables and integration work

Per neuron the five counts (radii, angles, additive phases, scalar Gaussians, ghost Gaussians) are SSI=(1,1,1,5,30), SII=(1,1,5,5,30), ISI=(20,20,1,5,30), III=(20,20,5,5,30), SIS=(1,1,5,1,30), ISS=(20,20,1,1,30), IIS=(20,20,5,1,30), SSS=(1,1,1,1,30) for C. The corresponding totals are 38,42,76,80,38,72,76,34. For W they are (1,1,1,1,2)=6 and (2,2,1,1,2)=8. All totals equal 2 n_F+n_delta+n_a+2g and multiply by L.

Analytic integration removes the Gaussian, scalar-phase and angular variables, leaving n_F radial variables per original neuron in that bookkeeping. The implemented finite-law reduction goes further: neuron partitions and frequency-pool factorization leave products of one-dimensional radial integrals for the active pools of each block. They do not numerically integrate an n_random*L dimensional array. Graph node and radial-symbol counts are saved in integration_and_feature_counts.json. Independent pools can factorize and simplify a graph despite their larger original parameter count. The 3 W and 35 C elementary field outputs per neuron are separate from the number of reusable frequency/phase feature evaluations. No proportional runtime saving is inferred and no runtime ranking is claimed.

parameter_budget_comparison.json compares SSI and III at exactly equal original real-variable budgets, using L=(320,152) and (4000,1900), fixed alpha=0,.5,1 and the saved R3 epsilon. At alpha=.5 and budget 152000, the larger-width baseline has TT selection/validation errors 377.316/76.9065, versus 660.006/133.891 for III. This is parameter-count matching, not equal runtime. The exact retained width polynomials supply those predictions without another sampling campaign or retuning. C's SSI and III TT graphs have respectively 86 and 30 radial symbols, despite the opposite ordering of original parameter counts.

## Reproduction and verification

From this workspace, use the project environment:

```powershell
.venv/Scripts/python.exe sharing_study.py all --workers 4
```

Individual stages and offline verification:

```powershell
.venv/Scripts/python.exe sharing_study.py search --regulators R3 R1 R2 --workers 4
.venv/Scripts/python.exe sharing_study.py validate --regulators R3 R1 R2 --workers 4
.venv/Scripts/python.exe sharing_study.py three --regulators R3 R1 R2 --workers 3
.venv/Scripts/python.exe sharing_study.py continuum
.venv/Scripts/python.exe sharing_study.py elementary
.venv/Scripts/python.exe sharing_study.py checks
.venv/Scripts/python.exe sharing_study.py boundary --workers 4
.venv/Scripts/python.exe sharing_study.py report
```

Completed position batches are reused only when their configuration, positions, integration order, compiler and numerical-execution fingerprints agree. Numerical definitions, NumPy/SciPy versions, native arithmetic sources and the sharing reduction are now fingerprinted. Earlier unfingerprinted position batches remain archived; a future rerun conservatively recomputes them. Byte-identical three-point graph source bindings are recorded in cache_source_bindings.json. Frozen physical readout changes require a new output directory. Conditional and graph records remain available; protocol_versions preserves successive source-hash records. source_snapshot and the final file manifest identify the delivered code and arrays. The selected-parameter files are preserved and hashed. PROTOCOL_CORRECTION.json records an initial optimizer-label correction: no Nelder–Mead run occurred; the executed algorithm was the pooled local-grid method above. No selected parameter or held-out prediction was changed by this metadata repair. The source uses CPU only and imports no benchmark into the forward estimator; continuum references enter separately in the declared comparisons.

Local Rich progress reports worker completions. The CPU smoke verifies that fingerprinted caches reproduce the same arrays.
