# Handoff: same-theory currents after manuscript reconciliation

The continuum direct/parent current-sector conclusion survives. Several finite-network interpretations required correction. The full derivations are in [CONVENTION_LEDGER.md](CONVENTION_LEDGER.md); results and limitations are in [REPORT.md](REPORT.md).

## Manuscript and conventions

`WZW.tex` was read completely and left unchanged. SHA256: `88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b`.

The exact polar law is $e^{-\epsilon_p p}/(2\pi Lp)$, where $L=E_1(\epsilon_p p_-)-E_1(\epsilon_p p_+)$. The normalizer is $Z=2\pi L$. For $x=2rp$, Bessel damping is $\epsilon_x=\epsilon_p/(2r)$; doubled harmonics use $\epsilon_p/(4r)$.

With raw Gaussian variances $v_b,v_g$, the canonical field factors are $A_b=2\sqrt{L/v_b}$ and $A_g=\sqrt{L/(iv_g)}$. Multiply the raw scalar by $A_b$ and both ghosts by $A_g$. The code variables are $s=-i\partial\phi_c$, $p_{\rm gh}=-\beta_c$, $q_{\rm gh}=-\gamma_c$. Raw manuscript currents are a different readout unless these factors are included.

The manuscript/current source issues are now explicit: scalar–derivative sign; omitted ghost variance factor; a factor of two in the coincident ghost fourth moment; an incorrect coefficient in the $h^2h^2$ expansion; and source-specific regulator, width and stress-denominator inconsistencies. No original source or manuscript was silently repaired.

Most substantially, expectation subtraction is not affine normal ordering. The literal normalized commuting stress has ghost coefficient $-k/(k+2)$ and no background charge. Full normal products give

```math
T=-\frac12:(\partial\phi_c)^2:
  -\frac{i}{\sqrt{2(k+2)}}\partial^2\phi_c
  -:\beta_c\partial\gamma_c:.
```

Here $k$ is level and the subscript $c$ denotes normalized fields. The regular-product calculation was checked directly using the saved A currents. At level three, the canonical central charge is 1.8; the normalized literal polynomial has twice its fourth-pole coefficient equal to 1.72 and is not that stress tensor.

The original SU(2) source/manuscript shares scalar and ghost frequencies; `same_theory` uses independent elementary species. A connected scalar–ghost fourth moment is explicitly nonzero at order inverse width for the shared law, and zero for the independent law. Elementary covariance agreement therefore does not identify these finite ensembles.

## Endpoint and learning results

The requested finite Cartan formulas were reproduced from the actual polynomials:

```math
C_A=\frac52K_2-K_1^2,\qquad
C_B=\frac{21}2K_2-9K_1^2.
```

$K_n$ denotes the normalized finite-annulus Bessel kernel. Their difference is $8(K_2-K_1^2)$, which vanishes in the controlled continuum limit. At the old finite benchmark, the values are 1.4072056144 and 1.5770108582.

Upper cutoff 80 at damping 0.000125 is decidedly not an infinite annulus: the Cartan values become -7.48476 and -36.65845. Even at damping 0.1, high derivative kernels expose substantial UV contamination. Halving damping while keeping an inadequate endpoint can make extrapolation worse.

The controlled fine comparison uses lower cutoff $10^{-5}$, upper cutoff 1,600,000, and damping 0.000125/0.0000625. UV tails and the missing IR interval are controlled separately. All five requested arms were run. Component patterns were excluded from calibration as well as discovery, with fresh positions and complex Ward separations.

| Arm | A fresh relative error | B fresh relative error | A maximum stress Ward residual | B maximum stress Ward residual |
|---|---:|---:|---:|---:|
| Canonical untrained | 0.000193731 | 0.000394481 | 5.33% | 42.2% |
| Perturbed initial | 0.0320093 | 0.188175 | 31.9% | 286% |
| Raw trained | 0.0000693231 | 0.000104871 | 5.21% | 40.7% |
| Untrained extrapolated | 5.97e-9 | 6.43e-8 | 0.0269% | 0.2408% |
| Trained through extrapolation | 4.26e-9 | 2.55e-8 | 0.0269% | 0.2406% |

**Extrapolation supplies most of the improvement.** Calibration supplies a smaller, nonuniform improvement. These are covariance-training results for regulated Gaussian expectations, not trained finite-network performance results.

## Actual finite-network evidence

The earlier angular U-statistic removed repeated indices and targeted the Gaussian limit. The new estimator retains the finite diagonal. Amplitudes and angles are integrated analytically; random radial pools are sampled from the exact positive law. Independent scalar pools can also be integrated exactly, but shared pools must be handled jointly.

Production used 8,192 independent ensembles for A at widths 2,048 and 8,192, and 16,384 for B at width 2,048. Both cutoffs and finite normalizers were evaluated. Real estimates were 1.49189 ± 0.01312, 1.50063 ± 0.00639, and 1.48636 ± 0.02804 respectively; uncertainties are one SE. Each agrees with its separately derived **finite-width** expected value within 0.65 SE in the real coordinate. Cutoff and width biases are tabulated separately in the report.

At fresh manuscript positions and damping 0.1, another 8,192 independent ensembles per case were drawn for both shared and independent pools at widths 2,048 and 8,192. The scaled Cartan imaginary mean, zero in the Gaussian limit, is resolved at both widths. For shared pools the estimates are $2.30344\times10^{-4}\pm2.18297\times10^{-5}$ and $6.10597\times10^{-5}\pm2.73656\times10^{-6}$, compared with exact finite means $2.42608\times10^{-4}$ and $6.06519\times10^{-5}$. One independent-pool estimate lies 2.37 SE from its prediction; it was retained.

These are stochastic estimates of genuine finite-network expectations. They are not raw samples of the full current-output law, because the stated variables have been conditionally integrated. They do not establish all-component finite-width Ward identities or learning equivalence.

## Control and cost

The wrong-current mixture remains exactly covariance matched in the continuum: all nine two-point entries agree to about 1e-15, while the mixed third-current discrepancy is 0.02237. At the controlled finite annulus its covariance mismatch is 3.8e-6; the third-current discrepancy persists. We explicitly do not call it exactly covariance matched at arbitrary finite cutoff.

For a single Cartan expectation, the frozen matched criteria were SE at most 0.03 and physical error plus uncertainty margin at most 0.1. A took 4.455 seconds for its predeclared 2,048-draw checkpoint; B took 363.299 seconds for 16,384 draws. Both passed, including a batch-mean cross-check. The measured ratio is about 81.6 **for this conditional estimator and tolerance**. It includes generation, both cutoffs and variance reduction. It is consistent with B having nine independent ghost terms and requiring more ensembles to match uncertainty.

The historical deterministic 3.12 ratio remains a different workload measurement. Neither ratio establishes a universal network compression or learning advantage. In fact this Cartan mean can be integrated completely by one-dimensional quadrature, which is the preferred method if this scalar expectation is the entire task.

## Status

The probability/readout dictionary, finite kernels, repeated terms, endpoint comparisons, five learning arms, wrong-current control, larger independent ensembles and matched-precision cost comparison are complete. CPU only; original manuscript and source hashes remained unchanged. Numerical checks and Progress Relay verification are documented in [REPRODUCING.md](REPRODUCING.md).

The appropriate surviving claim is a same-continuum-current-sector comparison with distinct regulated and finite-network behavior. A claim about learning still requires a specified finite-network target/loss that uses the remaining physical information. No algebra or generic metric campaign is needed to make the present result stronger.
