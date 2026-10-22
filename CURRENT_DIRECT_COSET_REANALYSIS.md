# Current direct/coset reanalysis

Version 1, 22 October 2026. CPU computations; all numerical results below are newly executed unless explicitly labelled imported or historical.

Storage update, 22 October 2026: at the user's request, the generated datasets,
compiled caches, plots and galleries were subsequently deleted from the working
directory. The findings below and their original output hashes remain; result
links name outputs to regenerate, rather than files still on disk. The original
executed source/report is pinned by commit `9c70ca0`. See
[the cleanup record](cleanup-20261022-v1/SUMMARY.md) and the updated
[regeneration instructions](current-direct-coset-20261022-v1/README.md).

The tested limiting SU(2)_3 current/stress sector agrees between W and C. Their current finite ensembles differ in regulator bias, finite-width corrections, calibration response and estimator fluctuations. C supplies additional accessible calibration directions, including very slow modes; extra dimension alone does not predict task performance. Alpha preserves each Gaussian covariance but changes finite-width responses and sampling variance. Measured costs apply to the named implementation and workload, with failed accuracy gates retained.

| Historical finding | Current test and settings | New result | Status | Precise scope |
|---|---|---|---|---|
| Same limiting sector | Current polynomial OPE, TT/TJ/TJJ/TTT and grades 1–4 | Current/stress residuals zero with existing 2e−12 polynomial trim; common measured c≈1.8 | Confirmed within numerical tolerance | Tested SU(2)_3 sector and low grades; no all-state proof |
| Different local ranges and conditioning | 104 real coordinates; M=I; continuum, Gaussian and finite L | Continuum ranks 2/8; finite spectra and containment below | Confirmed with changed finite ranks | Frozen gain family, bank, metric and tolerances |
| Metric and coordinate effects | Transport D, M, box, step cap and penalty | Transported trajectories agree; identity reset changes optimizer | Confirmed | Ensemble covariance calibration, not individual-network NTK |
| Alpha affects bias and estimation differently | Current TT bank and shared-law Cartan estimator | Objective- and width-dependent values below | Changed quantitatively | No historical optimum or universal alpha claimed |
| Two-point data insufficient | Current modified-readout parent-field mixing | Continuum JJ matches; affine closure fails; higher data distinguish it | Confirmed in continuum; finite matching changed | A negative control, not a third primary presentation |
| Calibration and extrapolation distinct | Five arms; R3 L=256 alpha=0; fixed endpoints | Actual signed-estimator outcomes and applicability below | Retested; cancellation not presumed | Separate control; fixed-epsilon main protocol unchanged |
| Evaluation/task/sampling costs differ | Three sequential fresh CPU workers; literal and conditional sampling | New workload timings and gate outcomes below | Remeasured | No universal complexity or inherited timing ratio |
| Three dense excluded C quartics | Bounded expanded, conditional and factorized compilation attempts | Resource limits; no finite numerical confirmation | Not resolved | Other fresh higher-point and six excluded patterns completed |
| Other ranks, charged sewing, O9, transfer, depth | Outside this protocol | No new result | Not rerun | Neither failed nor reconfirmed |

## Fixed conventions and compatibility

W is direct bosonic SU(2)_3 with one scalar and one beta/gamma pair. C is bosonic SU(6)_1/SU(3)_2 with five scalars and fifteen pairs. The three retained currents and eight denominator currents are the fixed projections t^a⊗I_3 and I_2⊗T^A of the **same parent fields**. C uses the explicit polynomial T_parent−(1/5)Σ_A :j_D^A j_D^A:_aff, including the current canonical affine derivative corrections. No retained-current Sugawara substitution, independent denominator draw, fitted current normalization or changed stress lift is used.

| Convention | Historical implementation | This execution |
|---|---|---|
| Spectral sharing | Independent species pools in the recovered finite-width drivers | One independent frequency vector per neuron, shared across every species; shared scalar phase |
| Amplitudes/ghost features | Former symmetric ghost feature convention | Current draft asymmetric internally coupled ghost features; independent Gaussian amplitude species |
| Normalization notation | Area normalizer included 2π | Radial Z=∫R p^(2alpha−1)dp; existing code stores law.L=Z and law.Z=2πZ; code unchanged |
| Regulators/endpoints | Historical cutoffs and tuning objectives | All three current fixed matched-minimax profiles, [0.01,1000] |
| TT objective | Historical absolute MSE on other banks | Complex relative RMS on exact saved disk64; reserved16 untuned |
| Broader bank | 13 patterns × 4 separated configurations | Same patterns, coordinate factors and Omega=I/104; current finite law |
| Holdout | An overlapping historical holdout was not independent | Disjoint coordinate split plus genuinely fresh positions and separate excluded components |

The current law is dnu=R_eta(p)p^(2alpha−1)dp dvarphi/(2πZ), with p^(−alpha) in every feature and C_phi=2√Z/sigma, C_beta=−i√Z/sigma, C_gamma=√Z/sigma. Gaussian amplitudes are species-specific; ghost partners have the prescribed internal coupling. Distinct neurons are independent. The old area/radial normalizer difference is notation, not an effect discovered here.

| Profile | R_eta(p) | Fixed epsilon_B |
|---|---|---|
| R1 | exp(−epsilon_B p) | 0.020669250392238714 |
| R2 | (1−exp(−p/epsilon_B))exp(−epsilon_B p) | 0.020649664545312287 |
| R3 | exp(−epsilon_B(p+1/p)) | 0.019802957858766932 |

These epsilon values were imported from the current infinite-width TT relative-RMS minimax selection and were not reoptimized for presentation, alpha, calibration direction or task. Current TT alpha selections and 5% RMS near-optimal sets are imported and hash-identified in [protocol.json](current-direct-coset-20261022-v1/protocol.json). Their values were checked by fresh integrations, not adopted as fresh experimental outputs.

## Observable definitions, splits and independent references

For TT, Q_s=(10/9)(z_s−w_s)^4 mu_X^TT(z_s,w_s), E_TT=√mean|Q_s−1|². All 64 ordered unit-disk pairs are used without a separation cut; the reserved 16 are evaluated without tuning. The complex deviation is squared before averaging. The separated response bank has 52 complex coordinates, realified as all real parts followed by all imaginary parts, ordered by pattern then configuration; y_X is this 104-vector and Omega=I/104 **after** its fixed engineering factors. Neither metric is inferred from the data. No zero-reference normalization or learned whitening occurs.

| Pattern index | Ordered operator pattern | Coordinate factor |
|---|---|---|
| 0 | J1 J1 | (z1−z2)^(sum dimensions) |
| 1 | J2 J2 | (z1−z2)^(sum dimensions) |
| 2 | J3 J3 | (z1−z2)^(sum dimensions) |
| 3 | J1 J2 | (z1−z2)^(sum dimensions) |
| 4 | J1 J3 | (z1−z2)^(sum dimensions) |
| 5 | J1 J2 J3 | (z1−z2)(z2−z3)(z3−z1) |
| 6 | J2 J1 J3 | (z1−z2)(z2−z3)(z3−z1) |
| 7 | J1 J1 J3 J3 | (z1−z2)^2(z3−z4)^2 |
| 8 | J1 J2 J1 J3 | (z1−z2)^2(z3−z4)^2 |
| 9 | J3 J3 J3 J3 | (z1−z2)^2(z3−z4)^2 |
| 10 | T T | (z1−z2)^(sum dimensions) |
| 11 | T J3 | (z1−z2)^(sum dimensions) |
| 12 | T J1 J1 | (z1−z2)^2(z1−z3)^2 |

Current dimensions in these fixed factors are h_J=1 and h_T=2. Positions are truncated to the number of insertions; no position-dependent factors are fitted.

| Configuration | Historical-protocol positions | Genuinely fresh positions |
|---|---|---|
| 0 | (1.3+0.1j), (0.8+0.2j), (0.3+0.05j), (-0.1+0.1j) | (1.67+0.22j), (0.83-0.19j), (0.77-0.21j), (-0.04+0.02j) |
| 1 | (1.55+0.3j), (0.91-0.1j), (0.42+0.12j), (-0.13-0.07j) | (1.33-0.14j), (0.79+0.24j), (0.36+0.08j), (-0.11-0.05j) |
| 2 | (1.6+0.15j), (0.61+0.21j), (0.53+0.23j), (-0.11+0.02j) | (1.51+0.13j), (1.02-0.16j), (0.25-0.13j), (0.19-0.12j) |
| 3 | (1.42-0.23j), (0.67+0.08j), (0.18-0.09j), (-0.12+0.03j) | (1.28-0.27j), (0.68+0.18j), (0.21+0.04j), (-0.08+0.07j) |

Calibration uses the first two configurations for patterns other than indices 1, 6 and 8: 20 complex/40 real training coordinates. The remaining 32 complex/64 real coordinates are disjoint held-out coordinates; algebraic relations can make them statistically dependent. **Independent position validation** uses all 13 patterns at the four frozen fresh configurations, including JJJ, JJJJ and TJJ. The TT reserved16 bank does not substitute for this higher-point bank. Six additional excluded patterns at fresh positions are J2 J3, J3 J1, J1 J3 J2, J3 J2 J1, T J2 J2, T J3 J3. The dense excluded quartics J1 J1 J1 J1, J1 J1 J2 J2, J1 J2 J2 J1 remain unresolved for C after bounded compilation attempts. No fitted point is relabelled independent validation.

Continuum benchmark labels come from separate existing contractions. The freshly reused current regression suite checks all nine ordered current OPEs, the stress OPE, current weight one, TT/TJ/TJJ/TTT and current-mode Grams through grade four. Both presentations give zero polynomial current/stress residuals after the existing numeric polynomial routine’s 2×10^−12 coefficient trim; this is a tolerance-based check, not a newly proved exact identity. Numerical mixed contractions agree at about 10^−15. Gram dimensions are 3,9,22,51 with numerical ranks 3,9,22,42 at 10^−8. The grade-four highest-root null and its overlaps are numerically small. These finite-grade checks do not prove equality of the entire Hilbert space. See [results/physics_controls/results.json](current-direct-coset-20261022-v1/results/physics_controls/results.json).

## Gaussian regulator bias and finite-width corrections

The finite expectation is evaluated with the current full-ensemble elementary Wick prescription and exact feature-index partitions. Repeated-neuron terms are retained. Gaussian amplitude integration is only an expectation-preserving reorganization; it does not replace finite moments by Gaussian moments or sample-conditional Wick subtraction. Isotropic same-insertion elementary ensemble subtractions vanish, including under the gains used here; conditional internal contractions remain in the estimator. No finite Gaussian W/C agreement is imposed.

| Profile | W Gaussian E_TT (64) | C Gaussian E_TT (64) | W validation16 | C validation16 |
|---|---|---|---|---|
| R1 | 0.0739512 | 0.236269 | 0.0744584 | 0.236524 |
| R2 | 0.0738915 | 0.238665 | 0.0743992 | 0.239567 |
| R3 | 0.108578 | 0.561155 | 0.112748 | 0.604345 |

For every coordinate, regulator bias=y_X(infinity)−y_reference, width correction=y_X(L,alpha)−y_X(infinity), and total residual is their sum. Their vector decomposition, complex/inverse-width coefficients and observable-family contributions are saved in [results/bias/arrays.npz](current-direct-coset-20261022-v1/results/bias/arrays.npz) and [results/bias/results.json](current-direct-coset-20261022-v1/results/bias/results.json). A fixed nonzero regulator bias cannot be removed merely by increasing sample count.

| Profile | Model | L | alpha | Regulator bias RMS | Width correction RMS | Total RMS |
|---|---|---|---|---|---|---|
| R1 | W | 256 | 0 | 0.782064 | 2410.24 | 2410.23 |
| R1 | W | 256 | 0.5 | 0.782064 | 686.036 | 686.037 |
| R1 | W | 256 | 1 | 0.782064 | 3422.28 | 3422.17 |
| R1 | W | 4096 | 0 | 0.782064 | 152.698 | 152.697 |
| R1 | W | 4096 | 0.5 | 0.782064 | 43.0238 | 43.0318 |
| R1 | W | 4096 | 1 | 0.782064 | 86.7776 | 86.7945 |
| R1 | C | 256 | 0 | 1.17094 | 78393.8 | 78394 |
| R1 | C | 256 | 0.5 | 1.17094 | 8309.65 | 8309.75 |
| R1 | C | 256 | 1 | 1.17094 | 1.66157e+08 | 1.66157e+08 |
| R1 | C | 4096 | 0 | 1.17094 | 665.104 | 665.395 |
| R1 | C | 4096 | 0.5 | 1.17094 | 150.817 | 151.093 |
| R1 | C | 4096 | 1 | 1.17094 | 743.44 | 743.274 |
| R2 | W | 256 | 0 | 0.768477 | 2237.14 | 2237.13 |
| R2 | W | 256 | 0.5 | 0.768477 | 686.797 | 686.798 |
| R2 | W | 256 | 1 | 0.768477 | 3431.13 | 3431.03 |
| R2 | W | 4096 | 0 | 0.768477 | 141.59 | 141.589 |
| R2 | W | 4096 | 0.5 | 0.768477 | 43.0716 | 43.0793 |
| R2 | W | 4096 | 1 | 0.768477 | 86.9829 | 86.9993 |
| R2 | C | 256 | 0 | 1.26941 | 61574.9 | 61575 |
| R2 | C | 256 | 0.5 | 1.26941 | 8324.78 | 8324.88 |
| R2 | C | 256 | 1 | 1.26941 | 1.6625e+08 | 1.6625e+08 |
| R2 | C | 4096 | 0 | 1.26941 | 603.926 | 604.219 |
| R2 | C | 4096 | 0.5 | 1.26941 | 150.994 | 151.266 |
| R2 | C | 4096 | 1 | 1.26941 | 744.127 | 743.952 |
| R3 | W | 256 | 0 | 0.634946 | 2057.36 | 2057.34 |
| R3 | W | 256 | 0.5 | 0.634946 | 726.848 | 726.841 |
| R3 | W | 256 | 1 | 0.634946 | 4052.17 | 4052.09 |
| R3 | W | 4096 | 0 | 0.634946 | 130.058 | 130.049 |
| R3 | W | 4096 | 0.5 | 0.634946 | 45.59 | 45.5875 |
| R3 | W | 4096 | 1 | 0.634946 | 96.3956 | 96.4009 |
| R3 | C | 256 | 0 | 3.78212 | 45371.5 | 45371.7 |
| R3 | C | 256 | 0.5 | 3.78212 | 9133.77 | 9133.83 |
| R3 | C | 256 | 1 | 3.78212 | 2.25194e+08 | 2.25194e+08 |
| R3 | C | 4096 | 0 | 3.78212 | 537.369 | 537.668 |
| R3 | C | 4096 | 0.5 | 3.78212 | 159.677 | 159.897 |
| R3 | C | 4096 | 1 | 3.78212 | 899.618 | 899.204 |

The 104-coordinate RMS can be large because the original engineering factors and Omega are preserved. It is not a percentage or the manuscript TT RMS. Each family’s full-metric squared contribution and within-family RMS are exported; large aggregate improvements can conceal individual deterioration. Numerical integration uses independently compared radial orders 24 and 40; finite-difference and rank sensitivity below include their observed differences, rather than treating integration bars as whole-network fluctuations.

One elementary mechanism check makes the shared-frequency effect explicit. For W’s existing scalar xi_b0 and its p=−beta, q=−gamma fields, at the four fresh positions in configuration 1, we evaluate E[xi1 xi2 p3 q4]−E[xi1 xi2]E[p3 q4]. The Gaussian factorization residual is below 9×10^−16. At finite L it equals a nonzero complex coefficient divided by L, with the coefficient changing under alpha. The independently evaluated L=256 and 4096 values agree after multiplication by L; [results/mixed_feature_mechanism.json](current-direct-coset-20261022-v1/results/mixed_feature_mechanism.json) retains the full values and radial-order checks. This is one elementary mechanism example, not a full bank covariance calculation.

| alpha | Complex coefficient of 1/L | Order24/40 coefficient difference |
|---|---|---|
| 0 | [-107.682, -223.757] | 1.377e-09 |
| 0.5 | [-386.276, -719.166] | 1.07778e-10 |
| 1 | [-8993.44, -14542.8] | 8.11237e-11 |

## Local response geometry and calibration directions

Each scalar species and ghost pair has an independent log-covariance coordinate: phi→exp(theta_phi/2)phi, beta/gamma→exp(theta_g/2)(beta/gamma), with identical input-derivative gains. W has two coordinates; C has twenty. Canonical normalizers, level/background-charge coefficients, current projections and all stress/affine polynomial coefficients stay fixed. These directions move away from the canonical algebra; they are neither exact conformal moduli nor the covariance-preserving alpha family. The species-resolved adapter retains gain exponents through the current readout compiler and differentiates their exponentials analytically, including all repeated-feature contributions.

The declared baseline is M_X=I in these log-covariance coordinates. A_X=Omega^(1/2)D_X M_X^(−1/2), H_X=A_X A_X^T. It is a chosen optimization metric across unequal parameter spaces, not a canonical physical identification. Singular values are computed from the actual population Jacobian, not a sampled individual-network NTK. Nonzero-range condition numbers are squared singular-value ratios. The resolved threshold is max(10^−9,10^−9 s_max,10 ||(D_40−D_24)/√104||_2); additional relative 10^−8 and 10^−10 ranks are exported.

| Regime | W rank | C rank | W cond(H) | C cond(H) | W outside C | C outside W |
|---|---|---|---|---|---|---|
| continuum | 2 | 8 | 137.993 | 4.02785e+09 | 4.11593e-15 | 2.44949 |
| exponential_Gaussian | 2 | 17 | 171.484 | 4.97733e+17 | 0.0133671 | 3.87301 |
| smooth-ir_Gaussian | 2 | 16 | 170.737 | 1.21982e+15 | 0.0139016 | 3.74168 |
| symmetric_Gaussian | 2 | 18 | 162.43 | 3.28379e+17 | 0.0278477 | 4.0001 |
| exponential_L256_a0 | 2 | 20 | 706.452 | 3.39752e+13 | 0.0793257 | 4.24338 |
| exponential_L256_a0.5 | 2 | 20 | 316.146 | 4.55335e+12 | 0.0932776 | 4.24367 |
| exponential_L256_a1 | 2 | 20 | 1050.6 | 6.37292e+11 | 0.681846 | 4.29708 |
| exponential_L4096_a0 | 2 | 20 | 198.777 | 7.66703e+13 | 0.024871 | 4.24271 |
| exponential_L4096_a0.5 | 2 | 20 | 21.4683 | 8.55985e+11 | 0.0246902 | 4.24271 |
| exponential_L4096_a1 | 2 | 20 | 61.0917 | 1.7137e+08 | 0.529676 | 4.27558 |
| smooth-ir_L256_a0 | 2 | 20 | 714.638 | 3.50392e+13 | 0.082552 | 4.24344 |
| smooth-ir_L256_a0.5 | 2 | 20 | 316.24 | 4.55481e+12 | 0.0930049 | 4.24366 |
| smooth-ir_L256_a1 | 2 | 20 | 1051.4 | 6.39069e+11 | 0.680973 | 4.29694 |
| smooth-ir_L4096_a0 | 2 | 20 | 176.735 | 6.02522e+13 | 0.0233367 | 4.2427 |
| smooth-ir_L4096_a0.5 | 2 | 20 | 21.476 | 8.78985e+11 | 0.0246005 | 4.24271 |
| smooth-ir_L4096_a1 | 2 | 20 | 61.1063 | 1.70762e+08 | 0.525989 | 4.27512 |
| symmetric_L256_a0 | 2 | 20 | 731.029 | 7.76521e+12 | 0.085399 | 4.2435 |
| symmetric_L256_a0.5 | 2 | 20 | 322.042 | 4.76243e+12 | 0.0846453 | 4.24348 |
| symmetric_L256_a1 | 2 | 20 | 1233.06 | 7.29259e+11 | 0.67841 | 4.29654 |
| symmetric_L4096_a0 | 2 | 20 | 158.102 | 4.53702e+12 | 0.019945 | 4.24269 |
| symmetric_L4096_a0.5 | 2 | 20 | 24.3528 | 1.87042e+12 | 0.0221525 | 4.2427 |
| symmetric_L4096_a1 | 2 | 20 | 65.8604 | 2.25109e+08 | 0.446304 | 4.26605 |

Directional containment uses ||U_W−U_C U_C^T U_W||_F and its reverse, so dimensions and non-nesting remain visible; it is not inferred from rank alone. Principal angles, all singular/eigen spectra, actual Jacobians, fields, gain-column family norms, parameter-mode contents, tolerance sensitivity and six frozen nearby points per setting are in [results/geometry/results.json](current-direct-coset-20261022-v1/results/geometry/results.json) and [results/geometry/arrays.npz](current-direct-coset-20261022-v1/results/geometry/arrays.npz). Continuum target alignment is undefined when its residual is only roundoff, and is labelled accordingly.

| Case | Principal angles (degrees) |
|---|---|
| continuum | 2.32601e-13, 3.01561e-14 |
| symmetric_Gaussian | 1.47992, 0.596783 |
| symmetric_L256_a0 | 4.89668, 0.149194 |
| symmetric_L4096_a0 | 1.14216, 0.0393811 |

The historical continuum ranks 2 and 8 survive this particular current bank, but they do not transfer to finite ensembles: C has 16–18 resolved Gaussian directions across the three regulators and 20 at the tested finite operating points, while W has two. Continuum W lies in C’s resolved range to numerical precision. At finite regulators the two ranges are not nested; for example, the R3 Gaussian angles are about 1.48 and 0.60 degrees, and the finite L=256 angles are about 4.90 and 0.15 degrees. Extra C directions therefore do not simply append to an unchanged W response.

| Canonical case | W nearby ranks | C nearby ranks | C order24→40 fixed-rank maximum angle (deg) |
|---|---|---|---|
| continuum | [2] | [10] | 6.79857e-14 |
| exponential_Gaussian | [2] | [19, 20] | 2.23326e-06 |
| smooth-ir_Gaussian | [2] | [19, 20] | 2.28621e-06 |
| symmetric_Gaussian | [2] | [20] | 5.55369e-07 |
| symmetric_L256_a0 | [2] | [20] | 6.65518e-06 |
| symmetric_L4096_a0 | [2] | [20] | 3.22299e-07 |

The canonical continuum rank need not persist after moving the covariance gains: those nearby points deform the algebra. Very small Gaussian singular values and the largest condition numbers are especially tolerance sensitive; the alternate ranks and fixed-rank order24/40 range changes quantify that sensitivity. Conditions are obtained by squaring resolved SVD ratios, rather than directly inverting a numerically singular 104×104 H.

| R3 L=256 alpha=0 | Rank threshold | Smallest resolved s | Target inaccessible fraction | Fast target weight | Slow target weight | Cost of accessible projection |
|---|---|---|---|---|---|---|
| W | 3.69827e-06 | 136.783 | 7.29772e-06 | 0.99912 | 0.00087314 | 0.506727 |
| C | 6.2901e-05 | 0.0225726 | 1.05096e-08 | 1 | 3.35054e-07 | 3491.83 |

Fast/slow means the first floor(rank/2), at least one, versus the remaining resolved singular modes in descending order; this split is declared for description, not a fitted threshold. The cost is ||M^(1/2)delta theta_min||² for the accessible **projection** only. It is not a cost for attaining the full target when a perpendicular residual remains. Mode coefficients and the perpendicular vectors are exported to permit that distinction to be checked.

At R3, L=256, alpha=0, C leaves a smaller **fraction** of its own continuum residual outside its tangent range, but that residual starts much larger than W’s. Its squared minimum local projection cost is about 3492 versus 0.507 for W in the declared log-covariance metric, and cond(H) is about 7.77×10^12 versus 731. These costs describe unconstrained linear projections; they neither satisfy the bounded nonlinear fit automatically nor establish that C can attain the common target. C’s tiny slow-mode target weights can still be expensive after division by tiny singular values.

At the representative R3 finite point, the exported unit C displacement has inaccessible squared fraction 1 in W. It is constructed inside C’s resolved range, then tested against W’s range; exact orthogonality or nested ranges is not assumed. Its 104 components, minimum parameter preimage and shrinking perturbations at parameter norms 10^−2,10^−3,10^−4 are exported. These tests compare the actual nonlinear observable change with its derivative prediction; the reported error must shrink before a linear interpretation is credible.

| Parent elementary field coordinate | Kind | Component of normalized log-covariance direction |
|---|---|---|
| g0_4 | beta/gamma pair | 0.497826 |
| g0_5 | beta/gamma pair | -0.497074 |
| b4 | scalar | 0.330854 |
| b1 | scalar | 0.299431 |
| b3 | scalar | -0.293909 |
| b0 | scalar | -0.291903 |
| g0_1 | beta/gamma pair | -0.199821 |
| g1_4 | beta/gamma pair | -0.190212 |

These are actual gains on the named parent scalar or internally coupled ghost pair, including the same gains on every derivative. The scalar/ghost columns in W change its one scalar covariance and its one pair covariance. In C, independent parent-species gains also change the denominator projections through the shared parent; they do not introduce independently sampled denominator fields or refit a current basis. Full 20-component preimages, gain-column family norms and singular-mode field contents identify which elementary variations generate the measured directions.

| R3 extra-C perturbation norm | Forward linearization relative error | Centered derivative relative error | Actual fraction outside W |
|---|---|---|---|
| 0.001 | 3.24669 | 9.21211e-05 | 0.368704 |
| 0.0001 | 0.32467 | 5.64318e-07 | 0.93438 |
| 1e-05 | 0.0324005 | 2.36029e-05 | 0.999204 |
| 1e-06 | 0.00252714 | 6.84599e-05 | 0.999995 |
| 1e-07 | 0.00501608 | 0.00209629 | 0.999992 |
| 1e-08 | 0.0422505 | 0.0154816 | 0.999391 |

The coarse 0.01 displacement is strongly nonlinear; finer steps of the **same** direction are required to enter its local linear regime. Centered differences and still smaller forward perturbations expose both curvature and the eventual floating-point floor. This verifies a centered local displacement available to C; it is not a common-continuum training victory or a global impossibility theorem for W. All containment statements refer to the resolved subspaces at their declared tolerances, especially for the small Gaussian fringe modes.

| Model | Theta finite-difference relative errors | Nearby ranks | Alpha column norm | Alpha outside gains / column norm | Resolved range rank after alpha |
|---|---|---|---|---|---|
| W | 2.3745e-08, 5.93628e-09 | [2] | 11977 | 0.00915417 | 3 |
| C | 9.48144e-09, 2.36835e-09 | [20] | 1.04652e+06 | 0.00135425 | 21 |

Alpha derivatives use the five-point Richardson combination of the frozen central steps 0.002 and 0.001. The added coordinate has metric 1, separately from the baseline gain comparison. A large alpha column can change a relative SVD threshold and obscure previously resolved gain modes; it cannot remove the exact response range. Accordingly, the joint SVD exports both base and appended ranks at the **same** joint threshold. A separate quotient test projects the alpha column outside the already resolved gain range, comparing its norm with ten times the projected finite-difference-step and order24/40 changes (and a 10^−9 normalized floor). Column normalization is used only to test a range; it does not change the alpha metric or H. Gaussian alpha derivatives vanish within each presentation. At the representative finite R3 point the range tests resolve an extra direction for both models; all other settings and numerical sensitivities are exported in [results/geometry/alpha_response_refined.json](current-direct-coset-20261022-v1/results/geometry/alpha_response_refined.json) and [results/geometry/results.json](current-direct-coset-20261022-v1/results/geometry/results.json). No extra neuron or exact conformal modulus is inferred.

## Alpha objectives and inverse-width structure

| Profile | Model | L | Imported TT alpha | Fresh E_TT 64 | Reserved16 E_TT | Fresh−imported |
|---|---|---|---|---|---|---|
| R1 | W | 256 | 0.466667 | 436.321 | 83.336 | -2.84217e-13 |
| R1 | W | 4096 | 0.466667 | 27.2672 | 5.20534 | 3.55271e-15 |
| R1 | C | 256 | 0.433333 | 8685.01 | 860.045 | -7.27596e-12 |
| R1 | C | 4096 | 0.466667 | 347.669 | 66.8832 | -1.7053e-13 |
| R2 | W | 256 | 0.466667 | 436.727 | 83.3871 | 2.27374e-13 |
| R2 | W | 4096 | 0.466667 | 27.2926 | 5.20852 | 1.06581e-14 |
| R2 | C | 256 | 0.433333 | 8693.41 | 860.304 | 0 |
| R2 | C | 4096 | 0.466667 | 347.985 | 66.9204 | 0 |
| R3 | W | 256 | 0.466667 | 461.457 | 86.7617 | 1.13687e-13 |
| R3 | W | 4096 | 0.466667 | 28.831 | 5.4086 | -3.55271e-15 |
| R3 | C | 256 | 0.4 | 9423.62 | 833.274 | -7.27596e-12 |
| R3 | C | 4096 | 0.466667 | 367.23 | 69.4702 | 1.7053e-13 |

The imported near-optimal sets remain the original 5% RMS sets; they are not absolute-MSE optima. Fresh TT results agree with the imports at numerical precision, while reserved pairs remain untuned. The six alpha points are the union of {0,0.5,1} and compatible TT selections; a minimum among these points is not a newly optimized global objective.

| R3 model | L | Objective | Best tested alpha | Value (own metric) |
|---|---|---|---|---|
| W | 256 | own-Gaussian width bias | 0.433333 | 716.32 |
| W | 256 | total continuum bank error | 0.433333 | 716.312 |
| W | 256 | amplitude-conditional Cartan SE | 0.5 | 12.4587 |
| W | 256 | amplitude-conditional Cartan RMS-MSE | 0.5 | 12.4587 |
| W | 256 | radius-conditional Cartan SE | 0.5 | 0.494395 |
| W | 256 | radius-conditional Cartan RMS-MSE | 0.5 | 0.494749 |
| W | 256 | residual radial Cartan SE | 0.4 | 0.0149781 |
| W | 256 | residual radial Cartan RMS-MSE | 0.4 | 0.0162667 |
| W | 4096 | own-Gaussian width bias | 0.433333 | 44.9303 |
| W | 4096 | total continuum bank error | 0.433333 | 44.9271 |
| W | 4096 | amplitude-conditional Cartan SE | 1 | 2.37128 |
| W | 4096 | amplitude-conditional Cartan RMS-MSE | 1 | 2.37155 |
| W | 4096 | radius-conditional Cartan SE | 0.5 | 0.123578 |
| W | 4096 | radius-conditional Cartan RMS-MSE | 0.5 | 0.12363 |
| W | 4096 | residual radial Cartan SE | 0.4 | 0.00339919 |
| W | 4096 | residual radial Cartan RMS-MSE | 0.5 | 0.00540816 |
| C | 256 | own-Gaussian width bias | 0.4 | 8114.37 |
| C | 256 | total continuum bank error | 0.4 | 8114.47 |
| C | 256 | amplitude-conditional Cartan SE | 0.5 | 52.4471 |
| C | 256 | amplitude-conditional Cartan RMS-MSE | 0.5 | 52.4473 |
| C | 256 | radius-conditional Cartan SE | 0.5 | 2.07942 |
| C | 256 | radius-conditional Cartan RMS-MSE | 0.5 | 2.08333 |
| C | 256 | residual radial Cartan SE | 0.4 | 0.134803 |
| C | 256 | residual radial Cartan RMS-MSE | 0.5 | 0.209887 |
| C | 4096 | own-Gaussian width bias | 0.433333 | 156.361 |
| C | 4096 | total continuum bank error | 0.433333 | 156.614 |
| C | 4096 | amplitude-conditional Cartan SE | 1 | 12.1015 |
| C | 4096 | amplitude-conditional Cartan RMS-MSE | 1 | 12.1078 |
| C | 4096 | radius-conditional Cartan SE | 0.5 | 0.519455 |
| C | 4096 | radius-conditional Cartan RMS-MSE | 0.5 | 0.610879 |
| C | 4096 | residual radial Cartan SE | 0.4 | 0.0305927 |
| C | 4096 | residual radial Cartan RMS-MSE | 0.5 | 0.323517 |

Finite-width coefficients are source-derived from the current exact feature partitions and then radially integrated, rather than fitted from archived arrays. The exact algebraic upper degree and numerically resolved coefficient vectors are distinguished. Each entire complex coefficient vector is tested; cancellation of one real component is not called cancellation of the observable. Horner evaluation is checked at held widths 512,1024,8192; these are consistency checks of the exact coefficients, not independent coefficient-fit validation. No historical polynomial degree is imposed.

| R3 model | alpha | Resolved leading 1/L power | Resolved max degree | Effective power L256→4096 | RMS coefficient of 1/L |
|---|---|---|---|---|---|
| W | 0 | 1 | 3 | 0.995892 | 533119 |
| W | 0.5 | 1 | 3 | 0.998716 | 186781 |
| W | 1 | 1 | 3 | 1.3484 | 394986 |
| C | 0 | 1 | 5 | 1.59993 | 1.66274e+06 |
| C | 0.5 | 1 | 5 | 1.4595 | 567399 |
| C | 1 | 1 | 5 | 4.48336 | 1.28849e+06 |

| R3 TT model | alpha | Source degree upper bound | Resolved leading power | Primary RMS of complex 1/L coefficient | Effective width power L256→4096 |
|---|---|---|---|---|---|
| W | 0 | 1 | 1 | 372759 | 1 |
| W | 0.4 | 1 | 1 | 119660 | 1 |
| W | 0.466667 | 1 | 1 | 118136 | 1 |
| W | 0.5 | 1 | 1 | 118710 | 1 |
| W | 1 | 1 | 1 | 233717 | 1 |
| C | 0 | 5 | 1 | 4.87553e+06 | 1.60502 |
| C | 0.4 | 5 | 1 | 1.56506e+06 | 1.16522 |
| C | 0.466667 | 5 | 1 | 1.5451e+06 | 1.18016 |
| C | 0.5 | 5 | 1 | 1.5526e+06 | 1.19211 |
| C | 1 | 5 | 1 | 3.0572e+06 | 3.51446 |

Coefficient resolution uses the exported radial-order differences. A finite-pair effective power can differ from the leading asymptotic power when higher powers are important. Alpha selection can substantially change coefficients without removing the leading vector. Per-family and symmetry checks are needed before calling an aggregate change an improvement.

Across the displayed R3 alpha points the complete leading coefficient remains nonzero: the asymptotic correction is still order 1/L. Alpha mainly changes that vector and the higher-order terms. In particular, W’s TT correction has exact source degree one, whereas C’s has degree at most five; C’s apparent L=256-to-4096 power near 3.51 at alpha=1 reflects substantial higher-order terms, not cancellation of the full 1/L vector. The broader bank prefers alpha=0.433333 for W among the tested points, while its imported TT selection is 0.466667. The scalar-controlled sampling estimator prefers 0.4 for variance, and can prefer 0.5 once continuum bias enters MSE. These are distinct tasks and finite tested sets.

| R3 canonical model | L | alpha | Maximum relative TJJ Ward | Maximum scaled TJJ translation |
|---|---|---|---|---|
| W | 256 | 0 | 5.44694 | 0.00135093 |
| W | 256 | 0.5 | 1.54886 | 0.0100691 |
| W | 256 | 1 | 0.475902 | 0.875033 |
| W | 4096 | 0 | 1.45491 | 8.38091e-05 |
| W | 4096 | 0.5 | 1.2813 | 0.000612185 |
| W | 4096 | 1 | 1.34581 | 0.0367996 |
| C | 256 | 0 | 1.12763e+06 | 2.34243 |
| C | 256 | 0.5 | 138616 | 1.01717 |
| C | 256 | 1 | 21.5329 | 554285 |
| C | 4096 | 0 | 88429.4 | 0.00942525 |
| C | 4096 | 0.5 | 5630.93 | 0.0227701 |
| C | 4096 | 1 | 964.973 | 4.75914 |

The additional canonical alpha symmetry control uses the same frozen separations/translation and unchanged readouts, at all six alpha points. Its full output is [results/symmetry_alpha/results.json](current-direct-coset-20261022-v1/results/symmetry_alpha/results.json). These tests distinguish improved aggregate TT/bank bias from Ward or translation improvement; no alpha was tuned on a symmetry residual.

| R3 TT-selected point | L | alpha | Increased complex bank errors /52 | Max relative Ward before→after | Max scaled translation before→after |
|---|---|---|---|---|---|
| W | 256 | 0.466667 | 27 | 5.44694 → 1.57119 | 0.00135093 → 0.00809482 |
| W | 4096 | 0.466667 | 26 | 1.45491 → 1.28205 | 8.38091e-05 → 0.000494186 |
| C | 256 | 0.4 | 19 | 1.12763e+06 → 113780 | 2.34243 → 0.583985 |
| C | 4096 | 0.466667 | 23 | 88429.4 → 6152.1 | 0.00942525 → 0.0184612 |

An increased coordinate here means a larger **complex** total-residual magnitude than at alpha=0, beyond 10 times the summed order24/40 changes plus 10^−9. The full coordinate changes, thresholds and operator/position indices are in [results/alpha_tradeoffs.json](current-direct-coset-20261022-v1/results/alpha_tradeoffs.json). The table makes the aggregate-versus-component distinction explicit; it is not a validation-based alpha retuning.

## Short calibration, local dynamics and coordinate controls

These are calibrations of ensemble correlators, not end-to-end training of arbitrary network weights. The common target is the same independent continuum vector. The fit is 0.5(y−target)^T Omega(y−target)+0.5×10^−6||theta||², restricted to training coordinates without renormalizing Omega. The ported bounded local least-squares routine uses 24 iterations, |theta_i|≤0.3, a physical step cap of 0.02 and actual-loss backtracking. Canonical and two frozen perturbed starts are included; no post-outcome optimizer budget is selected.

| Profile | Model | L | Canonical full RMS | Fit RMS before→after | Held-coordinate RMS before→after | Canonical fresh RMS | Trained fresh RMS | Active bounds |
|---|---|---|---|---|---|---|---|---|
| exponential | W | 256 | 2410.23 | 127.632 → 69.8785 | 3070.8 → 1691.58 | 4789.88 | 2638.56 | 2 |
| exponential | C | 256 | 78394 | 5891.51 → 2005.74 | 99824.5 → 32638.2 | 365283 | 119357 | 19 |
| exponential | W | 4096 | 152.697 | 7.95557 → 4.37661 | 194.55 → 106.744 | 303.444 | 166.564 | 2 |
| exponential | C | 4096 | 665.395 | 137.498 → 74.4461 | 841.221 → 1187.2 | 1827.3 | 2922.95 | 18 |
| smooth-ir | W | 256 | 2237.13 | 118.306 → 64.7777 | 2850.26 → 1569.66 | 4446.41 | 2448.66 | 2 |
| smooth-ir | C | 256 | 61575 | 4790.38 → 1690.1 | 78401.7 → 24723.8 | 298025 | 95715.7 | 18 |
| smooth-ir | W | 4096 | 141.589 | 7.37517 → 4.05981 | 180.397 → 98.9755 | 281.407 | 154.469 | 2 |
| smooth-ir | C | 4096 | 604.219 | 127.472 → 69.0494 | 763.611 → 1002.71 | 1631.17 | 2463.68 | 18 |
| symmetric | W | 256 | 2057.34 | 108.078 → 59.1819 | 2621.22 → 1443.03 | 4112.43 | 2263.99 | 2 |
| symmetric | C | 256 | 45371.7 | 3827.73 → 1425.21 | 57758.6 → 17376.8 | 236094 | 74148.2 | 18 |
| symmetric | W | 4096 | 130.049 | 6.73857 → 3.71337 | 165.695 → 90.9059 | 259.957 | 142.696 | 2 |
| symmetric | C | 4096 | 537.668 | 116.523 → 63.276 | 679.176 → 840.428 | 1432.99 | 2053.56 | 18 |

For the representative common-continuum task, fresh-position C RMS changes by a factor 0.314062 relative to its own canonical start, versus 0.550524 for W. The final C/W fresh RMS ratio is 32.7511. These are actual short-calibration outcomes at identical regulator/width/alpha, with unequal initial biases retained; they do not compare globally optimized presentations or isolate parameter dimension as a causal intervention.

At L=4096 the same canonical-start routine lowers C’s fitted error but worsens its fresh-position error for **all three profiles**. At R3 that error rises from about 1433 to 2054, while W falls from about 260 to 143. Thus C’s extra flexibility improves the declared R3 L=256 task relative to C’s own start, but supplies no uniform validation gain. Fresh response-kernel drift at the endpoint is 2.12711 for C at R3 L=4096; a globally frozen-kernel interpretation is unsupported. The centered shrinking-displacement control below is the separate test where the local approximation is valid.

| R3 L256 fresh family | W canonical→trained RMS | C canonical→trained RMS |
|---|---|---|
| JJ | 0.0293736 → 0.206268 | 0.203971 → 0.32547 |
| JJJ | 3.6095 → 2.00425 | 22028.9 → 8982.3 |
| JJJJ | 108.552 → 49.756 | 443151 → 135997 |
| TT | 0.0488335 → 0.39225 | 0.251174 → 0.134098 |
| TJ | 0.0253414 → 0.144614 | 0.228073 → 0.334612 |
| TJJ | 14826.4 → 8162.48 | 366750 → 125803 |

Full trajectories and every start are in [results/calibration/trajectories.npz](current-direct-coset-20261022-v1/results/calibration/trajectories.npz) and [results/calibration/fits.json](current-direct-coset-20261022-v1/results/calibration/fits.json). Perturbed starts test this short routine’s local behavior; they do not establish a global optimum. The attempt to match initial error magnitudes uses the same target, metric and physical box. Feasibility is exported in [results/calibration/matched_initial_attempts.json](current-direct-coset-20261022-v1/results/calibration/matched_initial_attempts.json); no comparison is silently forced when one presentation cannot attain the desired starting magnitude.

The matched-error attempt searches the frozen **uniform-gain line** within the physical box, targeting 1.05 times the larger canonical RMS. C reaches that magnitude in each tested setting; W does not reach it along that line. This is a failed matching attempt in the specified control family, not a proof of infeasibility throughout W’s full two-dimensional box. The additional C start is reported on its own; there is no claimed matched-error W/C trajectory comparison.

| Model (R3 L256) | Fresh RMS before→after | Excluded six-pattern RMS before→after | Max relative TJJ Ward before→after | Max scaled TJJ translation before→after |
|---|---|---|---|---|
| W | 4112.43 → 2263.99 | 9841.45 → 5686.2 | 5.44694 → 4.83394 | 0.00135093 → 0.000547509 |
| C | 236094 → 74148.2 | 122358 → 52237.1 | 1.12763e+06 → 322216 | 2.34243 → 1.33222 |

Ward tests use each deformed model’s own JJ and analytic insertion derivatives at three T-spectator separations (0.075,0.027,0.012); translation tests shift every insertion by 0.17+0.11i. Absolute scaled and relative Ward residuals are both retained, including when denominators are small. The scope is one current component and these frozen positions, not every Ward identity. [results/symmetry/fit_results.json](current-direct-coset-20261022-v1/results/symmetry/fit_results.json) reports each residual; [results/fresh_validation/results.json](current-direct-coset-20261022-v1/results/fresh_validation/results.json) and [results/excluded/results.json](current-direct-coset-20261022-v1/results/excluded/results.json) report families and excluded patterns individually.

The common six-pattern excluded RMS uses I_48/48; its W/C comparison shares the same fixed factors and metric. The additional three dense W quartics are evaluated at the representative R3 setting, yielding all nine W excluded patterns in a separate I_72/72 RMS. The latter is 1.13795e+06 before calibration and 458655 afterwards at L=256. [results/excluded/W_full_nine_results.json](current-direct-coset-20261022-v1/results/excluded/W_full_nine_results.json) reports both widths and all starts. It supplies no result for the unresolved C quartics, and is not mixed into the 104-coordinate training metric.

Centered displacement tests instead target each model’s own canonical output plus a frozen tangent displacement. At parameter amplitudes 0.01,0.001,0.0001, 40 steps compare actual dynamics with the initial linear prediction and track ||H(theta)−H(0)||/||H(0)||. They are local geometric controls, not common-continuum training tasks.

| Model (R3 L256) | Amplitude | Max linear prediction error / initial RMS | Max kernel drift |
|---|---|---|---|
| W | 0.01 | 0.00324136 | 0.0178025 |
| W | 0.001 | 0.000324501 | 0.00177301 |
| W | 0.0001 | 3.24537e-05 | 0.000177229 |
| C | 0.01 | 0.00122348 | 0.00698322 |
| C | 0.001 | 0.000122302 | 0.00069995 |
| C | 0.0001 | 1.22297e-05 | 7.00113e-05 |

The coordinate test uses theta=S zeta, S=diag(geomspace(0.2,5,p)), D_zeta=D_theta S and M_zeta=S^T M_theta S. Physical bounds and step caps are transformed through S; the quadratic penalty is ||S zeta||². With proper transport, H and physical trajectories agree up to floating-point arithmetic. Resetting the zeta metric to identity changes the optimizer. The gradient convention is D^T Omega(y−target)+lambda theta throughout.

| Model (R3 L256) | Transported max \|delta theta\| | Transported max output difference | Identity-reset final output difference |
|---|---|---|---|
| W | 1.6263e-19 | 0 | 0.0105844 |
| C | 4.06576e-20 | 0 | 1.5315 |

## Calibration versus regulator extrapolation

The historical signed estimator 2y(epsilon/2)−y(epsilon) was executed as a separate five-arm ablation, not substituted for the main fixed-epsilon protocol. At fixed endpoints, epsilon→0 approaches an **undamped finite annulus**, not the continuum CFT. A first-order epsilon cancellation requires an asymptotic expansion about that reference and does not remove endpoint bias. Here epsilon p_plus is about 20 (10 at half epsilon), and epsilon/p_minus for R3 is about 2 (1 at half); these are not uniformly small expansion parameters. R2 also has a nonanalytic exp(−p/epsilon) factor. Therefore the historical cancellation argument is not established at these settings.

| Model | Arm (R3 L256 alpha0) | Training RMS | Held-coordinate RMS | Fresh-position RMS | Maximum relative Ward residual |
|---|---|---|---|---|---|
| W | canonical_untrained | 108.078 | 2621.22 | 4112.43 | 5.44694 |
| W | raw_trained | 59.1819 | 1443.03 | 2263.99 | 4.83394 |
| W | untrained_extrapolated | 263.084 | 6323.31 | 8021.33 | 41.8095 |
| W | raw_trained_then_extrapolated | 144.139 | 3484.07 | 4419.96 | 32.976 |
| W | trained_through_extrapolation | 144.139 | 3484.07 | 4419.96 | 32.976 |
| C | canonical_untrained | 3827.73 | 57758.6 | 236094 | 1.12763e+06 |
| C | raw_trained | 1425.21 | 17376.8 | 74148.2 | 322216 |
| C | untrained_extrapolated | 3.1282e+07 | 8.93831e+07 | 3.67717e+07 | 33146.9 |
| C | raw_trained_then_extrapolated | 1.30129e+07 | 3.59148e+07 | 1.54366e+07 | 23855.4 |
| C | trained_through_extrapolation | 1.27357e+07 | 3.45792e+07 | 1.52103e+07 | 24481.6 |

At this finite setting the untrained signed estimator worsens fresh-position error in both presentations. Training through it also remains worse than the corresponding raw-trained arm. The especially large C deterioration shows that the historical extrapolation benefit does not transfer to this finite law and these endpoints; it is not evidence for a different canonical continuum theory.

The two trained signed arms use respectively the raw fit evaluated through the signed readout and a new bounded fit through that readout. The untrained signed arm isolates estimator change from calibration. All endpoints are retained; positive omitted-UV-tail envelopes are exported as bounds, not silently discarded, and are not full observable error bounds. Current Gaussian JJ/TT at epsilon fractions 1,1/2,1/4,0 identify the actual finite-annulus reference in [results/extrapolation/epsilon_applicability.json](current-direct-coset-20261022-v1/results/extrapolation/epsilon_applicability.json). Executed signed results describe an empirical control; they do not establish first-order cancellation or a superior regulator limit.

Sampling the signed control costs both evaluations. [results/extrapolation_sampling/results.json](current-direct-coset-20261022-v1/results/extrapolation_sampling/results.json) retains their joint real/imaginary covariance and checks Cov(2Y−X)=4Cov(Y)+Cov(X)−2(Cov(X,Y)+Cov(Y,X)); shared uniform inputs couple the full and half laws without changing their marginals. It is a canonical Cartan check, not a covariance estimate for the trained 104-coordinate bank.

## Estimator fluctuations, tails and accuracy gates

The sampling task is (z−w)^2 J3(z)J3(w), at z=1.3+0.1i,w=0.3+0.05i, with real/imaginary metric I_2/2. Literal products come from independent complete L-neuron networks. The amplitude-conditional estimator integrates the same Gaussian amplitudes while retaining common frequencies and scalar phases; its mean is unchanged, including repeated-index terms. Deterministic radial integration targets that same finite-law expectation. Neither conditional integration nor deterministic integration is an individual-network forward pass. Dropping repeated terms would define a different U-statistic and is not done.

Four independent repeats of 1024 complete networks/conditional banks are executed per frozen sampling cell (4096 total, batch16); deterministic order40/56 differences, real/imaginary means and covariances, repeat means and all seeds are saved in [results/sampling/results.json](current-direct-coset-20261022-v1/results/sampling/results.json) and the adjacent per-cell NPZ files. Raw ghost-stream product covariances and conditional scalar/ghost cross-covariances are retained. The nine active C ghost contributions share one conditional spectral kernel; they are not nine independent observations. Their conditional covariance has rank one in that stream index.

The generalized historical Hoeffding calculation uses the current jointly distributed S,G,H conditional kernels. For F=a S_bar+b(G_bar²+H_bar²), the diagonal terms remain in u=aS+(b/L)(G²+H²). The first projection is u−E[u]+2(1−1/L)b(mu_G delta G+mu_H delta H); the degenerate quadratic remainder supplies the other variance term. Means are anchored by current deterministic radial moments. Full-annulus, log-radius importance integration with four independent scrambled Sobol replicates at 2^16 and 2^18 points estimates the required one-neuron moments. This yields the **complete conditional Cartan variance**, not raw-network or full-bank variance. Exhaustive finite-distribution enumeration verifies the complex covariance formula.

| R3 model | L | alpha | Predicted conditional RMS SE, S4096 | Empirical / integrated variance | Resolution relative change | p<0.02 first-order share of full variance | Estimated samples for SE≤0.03 |
|---|---|---|---|---|---|---|---|
| W | 256 | 0 | 55.7986 | 1.05331 | 0.000673067 | 1.47719e-12 | 1.41698e+10 |
| W | 256 | 0.5 | 12.4587 | 0.973328 | 0.00274202 | 3.5266e-10 | 7.06417e+08 |
| W | 256 | 1 | 54.4935 | 0.0848163 | 0.00018326 | 0.544994 | 1.35147e+10 |
| W | 4096 | 0 | 13.9269 | 1.01105 | 0.00128294 | 1.46734e-12 | 8.82726e+08 |
| W | 4096 | 0.5 | 3.11285 | 1.00389 | 0.00279353 | 1.81209e-11 | 4.40994e+07 |
| W | 4096 | 1 | 2.37128 | 1.21452 | 0.0059711 | 0.0703647 | 2.55908e+07 |
| C | 256 | 0 | 235.762 | 1.05457 | 0.000140821 | 8.3362e-12 | 2.52968e+11 |
| C | 256 | 0.5 | 52.4471 | 0.973281 | 0.00260411 | 1.4596e-09 | 1.25187e+10 |
| C | 256 | 1 | 485.324 | 0.0661275 | 4.29991e-05 | 0.556526 | 1.07197e+12 |
| C | 4096 | 0 | 58.5133 | 1.01082 | 0.00121966 | 8.53372e-12 | 1.55821e+10 |
| C | 4096 | 0.5 | 13.0768 | 1.00376 | 0.00273324 | 4.5982e-11 | 7.78247e+08 |
| C | 4096 | 1 | 12.1015 | 1.66301 | 0.00406238 | 0.218742 | 6.66499e+08 |

Moment-integration replicate ranges and resolution changes measure numerical stability; they are not rigorous confidence bounds. The p<0.02 entry is a positive first-order contribution divided by the full conditional variance, not a raw-output or whole-bank tail fraction. Literal samples have only empirical variance; finite moments alone do not establish that short runs resolve it. Compare independent repeat means, maximum samples, top-1% centered second-moment shares and the conditional tail calculation before interpreting an apparently small SE.

The more integrated historical Cartan task is also adapted to the current law. The **radius-conditional estimator** integrates Gaussian amplitudes, scalar phases and frequency angles with the unchanged current pair compiler, leaving one shared radius per neuron. Its diagonal is E_angle(G_i²+H_i²), not E_angle(G_i)²+E_angle(H_i)². Keeping that distinction preserves the finite-L expectation. A second **residual-radial estimator** adds the fixed zero-mean scalar control variate a(E[S]−sample E[S|p]); its scalar expectation is computed by current numerical integration, without a continuum target. These are estimators of the unchanged readout, not alternate readouts or U-statistics that drop repeated terms.

The radius-conditioned target is checked against the independent full-current moment compiler at L=1,256,4096 before its production variance/sampling run. Complete real/imaginary covariance uses the joint shared-radius Hoeffding formula and the current radial quadrature at orders 24,40,56. It has deterministic moment-integration uncertainty, unlike whole-network fluctuations. Four new independent repeats of 1024 at R3, L=256/4096 and alpha=0,0.5,1 use seeds disjoint from the amplitude study. [results/radial_sampling/preflight.json](current-direct-coset-20261022-v1/results/radial_sampling/preflight.json), [results/radial_sampling/variances.json](current-direct-coset-20261022-v1/results/radial_sampling/variances.json) and [results/radial_sampling/samples.json](current-direct-coset-20261022-v1/results/radial_sampling/samples.json) retain targets, covariances, tails, replicates and numerical changes. This extension changes the estimator only; settings, readouts and accuracy gates stay fixed.

| R3 model | L | alpha | Estimator | Empirical RMS SE | Integrated-variance RMS SE | Finite-law SE gate | Continuum gate (integrated SE) |
|---|---|---|---|---|---|---|---|
| W | 256 | 0 | radius-conditional | 1.7993 | 1.80489 | no | no |
| W | 256 | 0 | residual radial | 0.0286599 | 0.0285869 | yes | yes |
| C | 256 | 0 | radius-conditional | 7.56017 | 7.58298 | no | no |
| C | 256 | 0 | residual radial | 0.257939 | 0.257282 | no | no |
| W | 256 | 0.5 | radius-conditional | 0.490475 | 0.494395 | no | no |
| W | 256 | 0.5 | residual radial | 0.01766 | 0.0185095 | yes | yes |
| C | 256 | 0.5 | radius-conditional | 2.0624 | 2.07942 | no | no |
| C | 256 | 0.5 | residual radial | 0.15894 | 0.166586 | no | no |
| W | 256 | 1 | radius-conditional | 0.765843 | 0.775 | no | no |
| W | 256 | 1 | residual radial | 0.591886 | 0.613113 | no | no |
| C | 256 | 1 | radius-conditional | 5.67353 | 5.83207 | no | no |
| C | 256 | 1 | residual radial | 5.32697 | 5.51802 | no | no |
| W | 4096 | 0 | radius-conditional | 0.447696 | 0.451191 | no | no |
| W | 4096 | 0 | residual radial | 0.00477562 | 0.00486868 | yes | yes |
| C | 4096 | 0 | radius-conditional | 1.8802 | 1.89516 | no | no |
| C | 4096 | 0 | residual radial | 0.0429806 | 0.0438181 | no | no |
| W | 4096 | 0.5 | radius-conditional | 0.123731 | 0.123578 | no | no |
| W | 4096 | 0.5 | residual radial | 0.00403562 | 0.00404147 | yes | yes |
| C | 4096 | 0.5 | radius-conditional | 0.519893 | 0.519455 | no | no |
| C | 4096 | 0.5 | residual radial | 0.0363206 | 0.0363732 | no | no |
| W | 4096 | 1 | radius-conditional | 0.125187 | 0.12438 | no | no |
| W | 4096 | 1 | residual radial | 0.0312231 | 0.0299848 | yes | no |
| C | 4096 | 1 | radius-conditional | 0.571382 | 0.561707 | no | no |
| C | 4096 | 1 | residual radial | 0.281008 | 0.269863 | no | no |

For this fixed scalar-control residual estimator, the observed C/W integrated variance ratio ranges from 81 to 81 over the frozen laws/widths. The actual current coefficients give b_C/b_W=9. The common radial ghost contribution therefore has nine times the centered amplitude, rather than nine-independent-pool averaging. Paired fresh residual draws verify that relation with maximum relative discrepancy 4.90726e-16; [results/radial_sampling/coefficient_audit.json](current-direct-coset-20261022-v1/results/radial_sampling/coefficient_audit.json) exports the coefficients and checks. This is an estimator-specific current-law variance relation, not a reused historical timing ratio or a statement that C takes that many times the arithmetic work. The amplitude-only estimator has a different variance ratio because its scalar fluctuations and cross-covariances remain.

The scalar control changes practical precision sharply. At R3, alpha=0.5 and L=4096, the integrated RMS SE for 4096 estimates falls from about 3.11 to 0.00404 in W, and from 13.08 to 0.03637 in C, relative to amplitude-only conditioning. W passes both frozen gates in that executed residual-radial cell. C’s finite-law bias there is about 0.3215 in I_2/2, already above the 0.1 continuum gate even with unlimited samples. W at alpha=1 and L=4096 passes the integrated sampling-SE gate but fails the executed total-error gate. An estimator improvement must not be attributed to a changed architecture, regulator or readout.

For independent estimates, MSE against the continuum is ||mu−reference||²_(I2/2)+tr(Sigma)/(2S). The first term is finite-law bias; the second is estimation error. Sampling-uncertainty gate SE≤0.03 and total-error gate observed continuum RMS+1.96 SE≤0.1 were frozen before production. The latter is a descriptive gate, not guaranteed Gaussian coverage for heavy tails. Integrated conditional variance supplies a separate gate audit. Sample/time requirements projected from variance and observed throughput are explicitly **estimates**, not executed experiments or certified bounds. Tight continuum gates with excessive fixed bias remain unattainable by sampling alone.

| Estimator | Executed cells | Empirical SE gate passes | Empirical total-error gate passes |
|---|---|---|---|
| literal network products | 72 | 0 | 0 |
| amplitude-conditional shared-bank | 72 | 0 | 0 |

## Measured computational workloads

Three fresh sequential workers per presentation use CPU only and OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1. Existing heatmap and study workers must be idle; unrelated user services are preserved. Each cold task constructs only its requested presentation, builds the explicit C denominator affine readout, compiles finite moments/gain dependence, sets up order40 radial coefficients, performs the 24-step calibration task and evaluates fresh positions. Persistent coefficient/graph storage is separately measured; warm population/Jacobian calls amortize that setup. The published timing record states memory, caches, precision and exclusions.

| Workload, seconds | W median [range] | C median [range] | C/W median ratio |
|---|---|---|---|
| current_construction | 0.0003106 [0.0002653, 0.0003837] | 0.011426 [0.007349, 0.013185] | 36.7869 |
| denominator_affine_preprocessing | not applicable | 0.0231741 [0.0162994, 0.0232283] | — |
| finite_moment_and_gain_compilation | 1.01394 [1.00017, 1.10597] | 28.8722 [28.4394, 32.7542] | 28.4753 |
| radial_setup_and_population_coefficients | 19.986 [19.4351, 20.3812] | 197.974 [196.852, 199.702] | 9.90564 |
| all_optimizer_work | 0.0281834 [0.0261453, 0.0345063] | 2.00044 [1.51634, 2.26654] | 70.9793 |
| declared_warmup | 0.0010193 [0.0007858, 0.0011363] | 0.0693158 [0.0527903, 0.0712623] | 68.0033 |
| 1000_warm_population_banks | 0.288143 [0.272909, 0.292259] | 20.7537 [19.1609, 24.7388] | 72.0258 |
| canonical_output_coefficient_collection | 0.0008609 [0.0008122, 0.0025277] | 0.0032538 [0.0028462, 0.0039527] | 3.77953 |
| 1000_warm_canonical_width_banks | 0.0077473 [0.0069953, 0.0105263] | 0.0098724 [0.0096047, 0.0133211] | 1.2743 |
| 200_warm_population_Jacobians | 0.125283 [0.12175, 0.241751] | 6.22635 [5.48451, 7.12822] | 49.6982 |
| fresh_position_integration_and_evaluation | 21.9118 [20.4226, 22.0576] | 204.554 [202.96, 204.81] | 9.33536 |
| production_task_seconds | 42.3735 [41.5494, 43.4813] | 434.247 [432.571, 435.978] | 10.2481 |
| production_including_startup_and_IO_seconds | 44.9333 [43.7778, 46.5917] | 441.357 [439.669, 442.392] | 9.8225 |
| including_interpreter_startup_seconds | 45.904 [44.9795, 47.6419] | 510.225 [500.49, 518.811] | 11.115 |

Hardware/runtime record: Windows-11-10.0.26300-SP0; Intel64 Family 6 Model 197 Stepping 2, GenuineIntel; 16 logical CPUs; Python 3.14.3; NumPy 2.4.3. Float and long-double mantissa precisions are 53 and 53 bits respectively on this host. Exact rational readout construction precedes numerical conversion; special-function evaluation and current floating-point reductions are unchanged.

A cold run means a fresh interpreter and empty process-local graph/coefficient caches. The operating-system file cache is not flushed; CPU affinity, boost frequency and unrelated background services are not controlled. The three-repeat ranges describe observed variation under those conditions, not confidence intervals or hardware-independent ratios.

The production-task total sums construction, denominator preprocessing, compilation, radial setup, optimizer and fresh-position work. Benchmark-only warm/Jacobian loops, coefficient-cache byte-count serialization and separate scientific validation are excluded. The startup-inclusive production estimate adds measured launch/label-load/result-IO overhead; raw launch-to-exit is also retained and includes the measurement loops. Warm-call counts are 1000 banks and 200 Jacobians, after three declared warmups. These are compiled population computations. No timing is called a raw neural forward or a universal complexity bound. Sampling is a separate alternative, not added to deterministic population computation.

The gain-dependent warm bank retains all species-resolved covariance gains. A separate canonical-coefficient collection phase freezes theta=0, followed by 1000 contractions of its exact inverse-width polynomial; that cheaper workload has no remaining covariance-gain freedom. Neither workload includes a new radial integration at each warm call. Their differing cache assumptions are explicit rather than combined into one evaluation ratio.

A separate set of three fresh workers per presentation compiles the **canonical-only** current readouts directly with the existing compiler, without a gain-response cache or optimizer. This measures the alternative one-off mean computation, followed by cached evaluation and fresh positions. Its outputs are cross-checked against the gain-dependent evaluator’s canonical finite mean; the comparison does not replace the explicit C stress readout by a continuum identity.

| Canonical-only workload, seconds | W median [range] | C median [range] | C/W median ratio |
|---|---|---|---|
| current_construction | 0.0002687 [0.0002107, 0.0002742] | 0.0061565 [0.0060542, 0.0089791] | 22.9122 |
| denominator_affine_preprocessing | not applicable | 0.0262051 [0.0238263, 0.0279084] | — |
| canonical_finite_moment_compilation | 0.594149 [0.396854, 0.601429] | 21.595 [20.2672, 22.1502] | 36.3462 |
| canonical_radial_setup_and_evaluation | 18.8269 [17.1528, 20.112] | 191.579 [188.421, 193.661] | 10.1758 |
| 1000_warm_canonical_banks | 0.0066266 [0.0066041, 0.0072509] | 0.0103353 [0.0090812, 0.0157302] | 1.55967 |
| canonical_fresh_position_evaluation | 18.1767 [18.1016, 18.496] | 199.392 [197.217, 206.402] | 10.9697 |
| production_task_seconds | 37.9247 [35.9239, 38.6107] | 413.151 [407.269, 420.363] | 10.894 |
| including_startup_and_check_label_load_seconds | 39.8583 [38.6701, 40.4019] | 418.961 [412.518, 426.591] | 10.5112 |

The largest canonical/current-gain relative mean cross-check discrepancy is 9.95529e-15. Canonical-only coefficient storage, graph sizes, memory and physical gate outcomes are in [results/canonical_benchmark/results.json](current-direct-coset-20261022-v1/results/canonical_benchmark/results.json). A cheap cached width contraction is not a fresh-position integral or an individual-network forward pass.

| Model | Compiled storage bytes (median) | Population coefficients bytes | Peak working set bytes (median) | Fresh bank 1% relative gate passes /3 |
|---|---|---|---|---|
| W | 228900 | 10944 | 2.18018e+08 | 0/3 |
| C | 9.62481e+06 | 16744256 | 1.24394e+09 | 0/3 |

A failed 1% fresh-bank gate has no measured time-to-accuracy. Increasing sample count does not repair deterministic regulator/width bias; the regulator is not retuned. TJJ symmetry acceptance is reported separately in the scientific diagnostics, whose preparation is excluded from these task clocks. There is no new epsilon or exhaustive alpha optimization campaign: compatible current epsilon/TT-alpha selections are reused. The six frozen alpha comparisons and their shared data generation are study overhead, separate from a production operating point; [results/study_overhead.json](current-direct-coset-20261022-v1/results/study_overhead.json) records those elapsed integration/analysis costs with their concurrency limitations. The imported current epsilon-search status records 141.3136 seconds; the imported heatmap renderer records 22.5756 seconds with zero new finite integrations. These are archived phase records, not newly measured costs or a complete account of earlier alpha-coefficient generation. That earlier complete search cost is not remeasured or silently charged as zero.

| Equal Gaussian-amplitude budget | L | Gaussian amplitudes | Shared spectral/phase coordinates | Gain coordinates | Canonical bank RMS |
|---|---|---|---|---|---|
| W | 4480 | 13440 | 13440 | 2 | 118.909 |
| C | 384 | 13440 | 1152 | 20 | 15733.7 |

Equal-L comparisons use 3L Gaussian amplitudes for W and 35L for C. The supplementary equal-amplitude budget uses W L=4480 and C L=384, both 13440 amplitudes. Shared frequencies/phases cost 3L real spectral/phase coordinates separately; gains cost 2 versus 20 parameters. Equal amplitude count does not equate compilation, arithmetic, spectral draws, error or optimization effort. Supplementary warm timings and literal/conditional Cartan results are exported under their actual widths.

| R3 alpha0.5 model | L | Estimator | 1024 estimates, seconds median [range] | Projected estimator-loop seconds for finite-law SE≤0.03 |
|---|---|---|---|---|
| W | 256 | literal | 0.136717 [0.130498, 0.13743] | — |
| W | 256 | conditional | 0.0955661 [0.0946472, 0.0981575] | 65927.2 |
| W | 256 | radius-conditional | 0.68339 [0.669384, 0.728724] | 742.393 |
| W | 256 | residual radial | 0.682121 [0.680971, 0.748878] | 1.03865 |
| W | 4096 | literal | 2.69614 [2.60182, 2.81794] | — |
| W | 4096 | conditional | 2.01212 [1.99674, 2.12166] | 86653.8 |
| W | 4096 | radius-conditional | 13.3147 [12.8966, 13.3933] | 903.709 |
| W | 4096 | residual radial | 13.6405 [13.1093, 14.9439] | 0.990205 |
| C | 256 | literal | 0.359494 [0.359088, 0.362119] | — |
| C | 256 | conditional | 0.101673 [0.0983342, 0.102036] | 1.24299e+06 |
| C | 256 | radius-conditional | 0.687687 [0.681877, 0.720602] | 13215.8 |
| C | 256 | residual radial | 0.698366 [0.690394, 0.746678] | 86.1345 |
| C | 4096 | literal | 6.48766 [6.32193, 7.21334] | — |
| C | 4096 | conditional | 2.11739 [2.10912, 2.12673] | 1.60923e+06 |
| C | 4096 | radius-conditional | 13.1278 [12.8176, 13.9323] | 15743.6 |
| C | 4096 | residual radial | 13.1753 [13.1249, 13.6552] | 77.4714 |

| Sampling worker, R3 L=4096 alpha=0.5 | Phase | Seconds median [range] |
|---|---|---|
| W | current_construction | 0.000307 [0.0002598, 0.0003105] |
| W | denominator_affine_preprocessing | 4.00003e-07 [3.00002e-07, 5.00004e-07] |
| W | Cartan_readout_setup | 4.06e-05 [3.58e-05, 4.24e-05] |
| W | spectral_CDF_and_normalizer_setup | 0.0029655 [0.0021796, 0.0032312] |
| W | deterministic_population_alternative | 0.0676966 [0.0656105, 0.0706337] |
| W | radial_scalar_control_setup | 0.0507181 [0.0503045, 0.0525857] |
| W | within_worker_seconds | 31.3836 [31.3612, 33.1721] |
| W | including_startup_seconds | 33.9968 [33.631, 36.2452] |
| C | current_construction | 0.0057266 [0.0048567, 0.0064943] |
| C | denominator_affine_preprocessing | 0.0241115 [0.0235545, 0.0248271] |
| C | Cartan_readout_setup | 7.77e-05 [7.48e-05, 8.61e-05] |
| C | spectral_CDF_and_normalizer_setup | 0.0030733 [0.0030446, 0.0030846] |
| C | deterministic_population_alternative | 0.0686139 [0.0673567, 0.0695121] |
| C | radial_scalar_control_setup | 0.048388 [0.048289, 0.0500277] |
| C | within_worker_seconds | 35.4265 [35.0684, 36.1956] |
| C | including_startup_seconds | 38.7189 [38.1237, 39.1244] |

These Cartan timings use three additional fresh sequential workers for each setting, plus the equal-amplitude-budget settings. They separate current/readout construction, shared-law CDF/normalizer setup, literal-network, amplitude-conditional, radius-conditional and residual-radial estimation, and a deterministic population alternative. Full worker/startup records are in [results/sampling_benchmark/results.json](current-direct-coset-20261022-v1/results/sampling_benchmark/results.json). Each displayed projection combines independently integrated estimator variance with measured estimator-loop throughput, excluding separately reported setup/startup. It is not an executed time-to-accuracy; the continuum gate can remain impossible despite a reachable sampling-SE gate. Raw-network matched-precision projections are not certified because their full variance is unresolved by the short raw sample.

The full sampling worker executes all four estimator loops for comparison; its launch-to-exit time is not the cost of any single estimator. A chosen residual-radial task requires its field/readout and spectral setup, scalar control setup and sampling loop, plus startup if requested; the separately timed deterministic current integral is an alternative, not a required extra stage of that task. Here the one-off deterministic Cartan integral is about a tenth of a second, whereas the residual-radial loop requires roughly one second for W’s projected SE gate. This narrow task therefore gives no reason to add sampled estimation to an already available deterministic expectation. These comparisons do not generalize to arbitrary observables.

## Higher-correlation negative control

The existing angle-0.1 parent-field current-mixing control is reconstructed using the current parent polynomials. Its continuum two-point maximum scaled discrepancy is 5.2148e-16; the existing affine-closure diagnostic refuses a nonconstant double pole. The old covariance argument is not assumed at finite parameters: the actual current two-point matrices are evaluated, and matching is not exact there. A finite mismatch alone does not identify whether orthogonality or variance matching is responsible. The differences are retained without refitting a basis or changing the law.

| Continuum higher control | Canonical scaled value | Modified scaled value | Absolute difference |
|---|---|---|---|
| J1 J2 J3 | [-1.887379141862766e-15, -1.4999999999999991] | [-1.9984014443252818e-15, -1.477630869359884] | 0.0223691 |
| J1 J1 J3 J3 | [2.3797978070404153, -0.261047551280019] | [2.377223386065361, -0.2558699114814287] | 0.00578235 |

| R3 alpha0 | Max scaled JJ difference | Complex scaled JJJ difference | Absolute scaled JJJJ difference |
|---|---|---|---|
| 256 | 0.00519943 | [-1.44467, -2.64036] | 81.9665 |
| 4096 | 0.00522465 | [-0.03487, 0.00173713] | 0.312684 |
| infinity | 0.00522633 | [0.000836805, 0.0296827] | 0.013945 |

Thus similar continuum two-point data do not certify a correct affine construction. At the tested finite settings this control also has detectable JJ differences; it cannot be advertised as exactly covariance matched there. It is deliberately modified readout data, not a third candidate in the primary W/C comparison.

## Evidence, numerical limits and reproducibility

The run is identified by protocol SHA-256 `809bacf73d71a5032e5db690f321061a828cc380742a0bf6261f2aeb700fa6a6`. [protocol.json](current-direct-coset-20261022-v1/protocol.json) binds current numerical source hashes, full-precision epsilons, alpha imports/near-optimal sets, seeds, patterns, positions, gains, splits, metrics and stopping rules. [README.md](current-direct-coset-20261022-v1/README.md) gives runnable command order. [SOURCE_MANIFEST.json](current-direct-coset-20261022-v1/SOURCE_MANIFEST.json) identifies published source; [RESULT_INVENTORY.json](current-direct-coset-20261022-v1/RESULT_INVENTORY.json) identifies retained local outputs. New code adapts historical drivers to current evaluators; it does not rebuild Wakimoto theory or modify correct normalization code.

| Central claim | Primary supporting local outputs |
|---|---|
| Continuum agreement and wrong-current test | [results/physics_controls/results.json](current-direct-coset-20261022-v1/results/physics_controls/results.json); [results/physics_controls/arrays.npz](current-direct-coset-20261022-v1/results/physics_controls/arrays.npz) |
| Actual response geometry | [results/geometry/results.json](current-direct-coset-20261022-v1/results/geometry/results.json); [results/geometry/arrays.npz](current-direct-coset-20261022-v1/results/geometry/arrays.npz) |
| TT selection compatibility | [results/tt_diagnostic/results.json](current-direct-coset-20261022-v1/results/tt_diagnostic/results.json); per-pair complex Q coefficients |
| Bias and width powers | [results/bias/results.json](current-direct-coset-20261022-v1/results/bias/results.json); [results/bias/arrays.npz](current-direct-coset-20261022-v1/results/bias/arrays.npz) |
| Nonlinear calibration and coordinates | [results/calibration/fits.json](current-direct-coset-20261022-v1/results/calibration/fits.json); [results/calibration/local_controls.json](current-direct-coset-20261022-v1/results/calibration/local_controls.json); trajectories NPZ |
| Fresh and excluded checks | [results/fresh_validation/results.json](current-direct-coset-20261022-v1/results/fresh_validation/results.json); [results/excluded/results.json](current-direct-coset-20261022-v1/results/excluded/results.json) |
| Ward/translation and signed ablation | [results/symmetry/fit_results.json](current-direct-coset-20261022-v1/results/symmetry/fit_results.json); [results/extrapolation/arms.json](current-direct-coset-20261022-v1/results/extrapolation/arms.json) |
| Estimator variance, tails and gates | [results/sampling/results.json](current-direct-coset-20261022-v1/results/sampling/results.json); [results/sampling/precision_audit.json](current-direct-coset-20261022-v1/results/sampling/precision_audit.json); [results/conditional_noise/results.json](current-direct-coset-20261022-v1/results/conditional_noise/results.json) |
| Workload-resolved cost | [results/benchmark/results.json](current-direct-coset-20261022-v1/results/benchmark/results.json); [results/sampling/timings.json](current-direct-coset-20261022-v1/results/sampling/timings.json) |

All these numerical arrays and caches remain local under the user’s no-dataset-upload instruction. Reports, source, frozen configurations, provenance and final figures are pushed; a GitHub checkout regenerates the excluded datasets using the documented local inputs. Existing campaigns and heatmap work are preserved. Historical timing ratios 3.12,1.48,81.6, old alpha optima near 1.04/0.48 and old polynomial degrees are comparison history only; none is reused as a current result. The recovery report [recovered-results-20261021/REPORT.md](recovered-results-20261021/REPORT.md) identifies that history.

Progress Relay uses the guide-specified wheel in the actual project virtual environment, one reporter per command, local tqdm and bounded shutdown. Live connection/flush, known/unknown totals, cancellation, worker failure and a safe actual finite-law script smoke were exercised; offline tests are separate. Lifecycle JSON files state connection and flush outcomes. These checks establish client-side connectivity and shutdown; only the user can confirm viewer display. Interrupted resource-limited exploratory workers are recorded as interrupted or failed, not successful physics tests.

Numerical rank is bank-, metric-, tolerance- and operating-point-dependent. Tiny singular values do not by themselves demonstrate useful calibration. The finite conditional-variance calculation has integration uncertainty and does not supply raw-network or dense bank covariance. Short bounded fits do not establish global optima. The signed estimator has no established leading-error cancellation at the current endpoints. Three excluded dense C quartics remain unresolved; all other completed tests are reported without requiring unrelated studies to finish.

## Figure captions and manuscript text

**response_spectra.** Left to right: continuum, R3 Gaussian, R3 L=256 alpha=0. Blue W; orange C. Dotted lines are the corresponding rank thresholds; identical axes. [PDF](current-direct-coset-20261022-v1/figures/response_spectra.pdf) / [PNG](current-direct-coset-20261022-v1/figures/response_spectra.png)

**alpha_objectives.** R3 L=256. Blue W; orange C. TT solid circles: 64 primary pairs; dashed squares: reserved 16. Other panels use the distinct 104-real-coordinate metric. Six frozen alpha points only. [PDF](current-direct-coset-20261022-v1/figures/alpha_objectives.pdf) / [PNG](current-direct-coset-20261022-v1/figures/alpha_objectives.png)

**accessibility.** R3 L=256 alpha=0. Left: unit C response displacement (orange) and its W projection (blue), in the declared observable metric. Right: continuum-target weight in ordered resolved response modes. [PDF](current-direct-coset-20261022-v1/figures/accessibility.pdf) / [PNG](current-direct-coset-20261022-v1/figures/accessibility.png)

**local_dynamics.** Centered own-output R3 L=256 tests. Blue W; orange C. Initial tangent parameter amplitudes 0.01 solid, 0.001 dashed, 0.0001 dotted; 40 steps. These are not common-continuum fits. [PDF](current-direct-coset-20261022-v1/figures/local_dynamics.pdf) / [PNG](current-direct-coset-20261022-v1/figures/local_dynamics.png)

**cartan_fluctuations.** R3 L=256, normalized Cartan product. Left: empirical SE, raw dashed and amplitude-conditional solid. Right: conditional Hoeffding variance prediction, with spread across four independent one-neuron moment integrations (not a confidence interval). Blue W; orange C. [PDF](current-direct-coset-20261022-v1/figures/cartan_fluctuations.pdf) / [PNG](current-direct-coset-20261022-v1/figures/cartan_fluctuations.png)

**estimator_variance.** Blue W; orange C. Left: R3 L=4096 alpha=0.5, literal-network empirical SE, followed by integrated-variance amplitude-, radius-, and residual-radial estimator SEs. The literal variance is not tail certified. Right: residual-radial SE versus the six frozen alpha points, L=256 solid and L=4096 dashed. Dotted grey is the 0.03 finite-law uncertainty gate. All estimates target each presentation's unchanged finite mean; deterministic integration error is not a network fluctuation. [PDF](current-direct-coset-20261022-v1/figures/estimator_variance.pdf) / [PNG](current-direct-coset-20261022-v1/figures/estimator_variance.png)

**workload_times.** R3 L=256 alpha=0, fresh sequential single-thread CPU workers. Blue W; orange C. Median and observed range of three repeats; exact phase definitions and failed accuracy gates are in the report. Warm phases are already compiled population evaluations. [PDF](current-direct-coset-20261022-v1/figures/workload_times.pdf) / [PNG](current-direct-coset-20261022-v1/figures/workload_times.png)

Graphics have no titles, subtitles, legends or panel letters. The captions above and the LaTeX passages supply their interpretation. Manuscript-ready text is in [SECTION4_CURRENT_DIRECT_COSET.tex](current-direct-coset-20261022-v1/SECTION4_CURRENT_DIRECT_COSET.tex); technical details are in [APPENDIX_RESPONSE_COST.tex](current-direct-coset-20261022-v1/APPENDIX_RESPONSE_COST.tex).

## What this rerun establishes

For these specified neural presentations, the tested limiting current/stress theory agrees, while finite approximation and computational behavior depend on the elementary neural presentation, the regulator, alpha, width, calibration metric and estimator. The response arrays demonstrate what each frozen calibration family can reach locally; trajectories test what the short nonlinear routine actually improves; independent position/component and Ward checks expose its limits. Sampling and cost records distinguish an expectation from a network realization and a failed accuracy gate from a successful task. This does not establish universal superiority of either presentation, an exact conformal modulus, equality of every finite Gaussian mean, or a global training/complexity theorem. The other rank/depth/sewing/transfer/compression studies remain outside this rerun.
