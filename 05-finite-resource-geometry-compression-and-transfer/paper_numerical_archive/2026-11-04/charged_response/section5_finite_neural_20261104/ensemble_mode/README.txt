EXACT FINITE-WIDTH EXPECTATIONS OF THE ANGULAR CHARGED PROBES
4 November 2026

This supplementary calculation evaluates the full two-stage expectation of the
already defined finite-grade angular charged-polynomial readout. It does not
substitute determinant(meanGamma) for the finite-neural moment, fit a polynomial
to KZ values, change frozen learning, or claim a bare-point/all-grade theorem.

METHOD

The actual three-mode empirical pairing has five nonzero entries:
  a=Gamma11, b=Gamma13, c=Gamma22, d=Gamma31, e=Gamma33.

extract_mode_polynomials.py constructs the exact polynomial in these entries
by expanding the actual Fock excitation-state determinant minors and contracting
the fixed physical Riesz ket/bra arrays. This is combinatorial polynomial
extraction, not an interpolation/fit. At grade0,1,2 there are respectively1,2,5
monomials in every channel; the complete support is
  a²; ac,a⁴; c²,bd,ae,a³c,a⁶.
It reconstructs the production coefficient calculation at ten independent
complexGamma fixtures within3.18e-15.

Each entry is an empirical mean of independent one-feature contributions:
  Gamma_nk = (1/L) sum_j g_nk(p_j) exp(i(k-n)phi_j),
  g_nk(p) = -2(-1)^n Z i^(n-k) R^n S^(1-k)
                J_n(2pR) J_(1-k)(2pS),
for alpha=.5. The frequency density is exp(-epsilon p)/Z with uniform phi.

For a degree-r monomial, every set partition of its r labelled factors is
included. A partition with b blocks contributes (L)_b/L^r times the product of
the corresponding one-feature block moments. The maximum degree is6, with203
partitions. A block's angular integral is zero unless its total k-n harmonic is
zero. Surviving radial Bessel-product moments are integrated directly on the
declared regulated annulus. This keeps all repeated-feature finite-width terms.

The actual parameters are epsilon=.02, p in[.001,400], R=1, S=.5, alpha=.5.
Composite unit-width panels with16and28 Gauss nodes independently evaluate the
radial integral. All five single-factor means match the independently adaptive
mean_modes calculation within1.44e-15. An additional adaptive calculation checks
the largest one-feature moment E[g11^6]=128843195.4739125 with relative discrepancy
1.16e-11. Its absolute discrepancy0.00149 is small relative to this large moment;
do not misstate that check as an absolute1e-11error.

RESULTS

At the same fixed CAR-reference normalization and physical evaluation nodes as
the frozen finite-grade study, full finite-width frequency-averaged responses
have the following RRMS against independent full KZ transport:

L             SU2_3          SU3_2
32768         .02641266      .02863166
131072        .02746180      .02967595
524288        .02772417      .02993716
2097152       .02778976      .03000247

At L2097152 maximum-node relative errors are3.6404% and4.2536% respectively.
The finite-width correction can partly cancel the fixed-regulator bias; no
monotonicity of physical error withL is claimed. At small widths the ensemble
moments are badly distorted: L4 gives errors565.36and307.18. Those failures are
retained. No bank, width, or seed was dropped.

The pairing of the two MEAN response matrices has5.435%relative flatness defect
atL2097152. This is not the expectation of a bilinear pairing evaluated on the
same random bank. The present calculation computes each response's true full
finite-width expectation; shared-bank products would require degree up to12 and
are a separate moment problem. If source/target banks are independent, products
of their means have the usual independent-ensemble interpretation.

Polynomial coefficient refinement errors are≤8.9e-16at the high widths. AtL4,
where coefficients are enormous, the maximum absolute refinement is1.46e-11.
No nonlinear neural-response normalization is introduced.

ARTIFACTS AND REPRODUCTION

- MODE_POLYNOMIALS.npz: all extracted coefficient vectors and exponent arrays.
- POLYNOMIAL_EXTRACTION.json: production reconstruction checks and identities.
- FINITE_L_MODE_EXPECTATIONS.npz: full expected coefficients/response matrices
  for widths4,16,64,256,32768,131072,524288,2097152.
- FINITE_L_MODE_EXPECTATIONS.json: quadrature checks, physical errors, scope.

The coefficient/source probes are unchanged. These are supplementary analytic
evaluations after the frozen learning campaign; they do not amend its primary
gate. Saved beta predictions can be evaluated through these exactensemble
operators without retraining, but such a robustness result must remain labelled
postconfirmation.

Run from this directory in a working copy:
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python extract_mode_polynomials.py
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python exact_mode_expectation.py

The first script reads the prior physical capability arrays through the
identified neural_mode_substitution module. That module uses the already
delivered prior capstone files. NumPy and SciPy are required; there is no
training, cloud allocation, network access or external dataset acquisition.
