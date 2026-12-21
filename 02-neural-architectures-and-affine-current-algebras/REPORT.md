# Independent neural Wakimoto sign audit

1 October 2026. CPU only. No legacy accelerator module was imported or GPU
queried. The calculation and paper insertion agree for the **corrected,
normalized continuum Gaussian SU(2) current sector**. The literal notes and
raw implementation are not silently certified as that construction.

## Verdict

| Definition | Verdict |
|---|---|
| Literal raw cosine/trigonometric fields inserted into the historical readouts | Do not have the declared unit contractions or affine normalization. The scalar derivative expectation has an explicit sign error. |
| Normalized fields with the negative ghost convention and transported currents | All nine exact ordered affine OPEs close at positive level `k`. |
| Positive ghost convention with the complete gamma sign transport | Identical physical currents, stress and correlators; all nine exact OPEs close. |
| Elementary ghost-sign flip with the old readouts unchanged | Fails; for example `he=-2e/d`, `ef=-k/d^2-h/d`. |
| Literal commuting stress after canonical elementary normalization | Fails the full Virasoro/current tests. Its fourth-pole diagnostic is not a central charge. |
| Stress from calculated affine regular products | Full Virasoro OPE, current weight one, TTT and TJJ checks pass; signed `c_TT=3k/(k+2)`. |
| Pure commuting bilinear comparator | Its Wick-scope obstruction is valid, with `Xi=-1`; it does not apply to the full nonlinear/derivative/scalar Wakimoto ansatz, which has `Xi=+1`. |

Required repairs are `A_b=2sqrt(L/v_b)`, `A_g=sqrt(L/(i v_g))`, the full
raw-coordinate coefficient transport in `CONVENTIONS.md`, and replacement
of mean-subtracted commuting Sugawara multiplication by affine normal
products. This introduces `-i partial^2 phi/Q` and changes the ghost stress
coefficient to `-1` in the primary convention. The original sources are
preserved, and both literal and corrected conventions are evaluated.

## Signed central-charge results

Computed and target columns are separate. Each computed value follows from
twice the calculated signed identity fourth pole and agrees with TTT.

| k | Computed affine level | Computed c | WZW comparison target | Literal normalized k+2 diagnostic | Legacy normalized k+1 diagnostic |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 1 | 11/9 | 11/4 |
| 2 | 2 | 3/2 | 3/2 | 3/2 | 8/3 |
| **3** | **3** | **9/5 = 1.8** | **9/5 = 1.8** | **43/25 = 1.72** | **43/16 = 2.6875** |
| 4 | 4 | 2 | 2 | 17/9 | 68/25 |
| 5 | 5 | 15/7 | 15/7 | 99/49 | 11/4 |
| 10 | 10 | 5/2 | 5/2 | 43/18 | 344/121 |

The last two columns fail stress/current consistency, including at `k=2`
where one fourth-pole number coincides accidentally. Omitting only the
background charge gives a valid **auxiliary** Virasoro tensor of `c=3` but
fails the current test: `Th` and `Tf` retain third poles. It would be false
to call that negative control's TT Virasoro identity a failure.

## Independent routes and common dependencies

**A: exact algebra.** `exact.py` expands commuting elementary normal
polynomials, all bipartite contractions and the Taylor coefficients of
uncontracted left fields. Affine regular products use the calculated regular
coefficient. Vacuum correlators use complete labelled pairings, not the OPE
recursion. Affine Ward recursion is a separate comparison. All nine current
OPEs for both signs, nine Cartesian OPEs, all 27 Cartesian three-current
components, five symbolic four-current channels, complete TT and T-current
OPEs, TTT and nine TJJ channels are checked. Symbolic coefficients are never
thresholded. Generic 2-by-2 symbolic matrices reproduce the comparator's
central form, bracket and three-current spectator expression.

**B: actual feature integrals.** `FeatureIntegral` integrates the linear
trigonometric maps over the specified positive radial/angle/phase law.
It does not consume target WZW formulas. Bessel momentum quadrature,
independent Laplace reduction and finite Wirtinger differences check that
route. The largest observed elementary quadrature refinement change is
`1.14e-13`; the largest fourth-moment reference refinement change is
`1.90e-13`. Both insertion-point derivative errors are below `3.40e-10`.
The spectral bank contains 54 level/regulator/configuration entries, each
with `hh,ef,ehf,efef,hhef,TT,TTT,Tef,Thh`.

At `k=3,r=1`, momentum dampings `0.1,0.03,0.01,0.003,0.001` give signed
Gaussian `2d^4<TT>` values `1.498500,1.705905,1.768294,1.790453,1.796814`.
The remaining `-0.003185812` at the last setting is damping bias, not sampling
error. With `p_IR=1e-6`, `p_UV=100/epsilon_p`, the IR K1 tail is at most
`1e-12` and the UV K4 tail at most `1.28e-26` at `r=1`. Bounds for every
tested derivative/radius are saved. Numerical roundoff remains separate.
No endpoint is silently identified with infinity and no coincident pole is
extracted at fixed smooth cutoff.

**C: fresh finite features.** The final seed uses 4096 networks per width
and pool choice at `m=8,32,128`; two additional complex configurations use
1024 each at `m=32`, with independent seeds. Fixed positive-law parameters
are `p_IR=.08,p_UV=3,epsilon_p=.7`. These moderate-cutoff samples verify
finite-law implementation, not continuum precision. Conditional amplitude
integration retains internal contractions, scalar phases, repeated features
and actual shared frequency pools. Raw-network controls draw ordinary
amplitudes on the same pools and have separately recorded uncertainty.

The independently integrated finite-degree-four references check `hh,ef,TT`
and the mixed scalar/ghost four-point channel. In the principal final bank,
the largest real/imaginary discrepancy is 2.85 observed standard errors
across all these comparisons. This is a bounded consistency observation,
not a simultaneous confidence guarantee. The TT real errors at shared
widths 8,32,128 are respectively `.350,.0615,.0155`; at independent widths
they are `.202,.0341,.0109`. Raw high-degree estimates can be much noisier.
Block means, separate complex errors, half-sample means, maximum block
magnitudes and reblocking at 64/128/256 are retained. Higher sampled
`ff,ehf,hhef,TTT,Tef` channels without independent closed finite-width
references remain diagnostics; their precision is not declared passed.

A and B share polynomial definitions. B's Gaussian bank and C use a generic
complete-pairing utility in `features.py`; A uses a separate exact matching
implementation. B's one-feature quadrature and C's fresh sampler share only
the explicitly audited coefficient map; their radial integration and
acceptance/rejection sampling are different. No two wrappers around a
precomputed affine answer are counted as independent measurements.

## Software and documents

The audit includes offline algebraic and numerical regressions. The 128-sample CPU smoke exercises the exact, spectral and finite-width phases with local Rich progress.

The paper subsection compiles to three pages; the wrapper with contraction
appendix compiles to five pages using the installed local compiler. Every
page was rendered and visually inspected; references and citations resolve
without overflow. The app's built-in compiler could not initialize, with
`Unable to find standard directories for platform`; source editor tabs were
requested and retained. The external full draft is not certified to compile:
its cited bibliography files and figure paths are not supplied in its
directory. The isolated wrappers require none of those external files.

The authorized `WZW-project-notes/draft.tex` was edited in place: its
Wakimoto subsection is the final `WAKIMOTO_PAPER.tex`, the longer checks
appendix is included, and the obsolete unresolved-sign note is replaced by
the scoped audit conclusion. `draft.before_audit.tex` preserves the exact
pre-edit bytes; `draft_changes.patch` gives the focused review diff.
`WZW.tex` is untouched, with SHA256
`88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b`.
The final `verification_manifest.json` records artifact byte hashes,
source preservation, manuscript inclusion and compilation limitations.
The new verified bibliography keys are supplied separately in
`WAKIMOTO_REFERENCES.bib`; the full draft needs them in its project
bibliography when those files are available.

## Remaining qualifications

- The literal notes are internally inconsistent as a unit-normalized
  Wakimoto specification, even though their corrected feature family is
  sufficient for the stated continuum current sector.
- Shared and independent finite laws are different. No joint regulator/width
  limit estimate, zero-mode construction, integrable-module reconstruction,
  screening-contour computation or full nonchiral WZW model is established.
- The compact affine sign is not a proof of pointwise Hermiticity, positivity
  of the whole auxiliary state space, or absence of a Monte Carlo sign problem.
- de Boer–Fehér's actual conventions and their explicit map were read and
  checked. The publisher's Di Francesco–Mathieu–Sénéchal preview does not
  expose its Wakimoto section; precise textbook-convention verification
  remains inaccessible. Bibliographic metadata, not that unseen formula,
  is verified for that book.
- The separately unresolved direct-action program and its earlier ensembles
  are unchanged. This reference audit does not solve that program.

See `REPRODUCING.md`, the three derivation/convention files, the raw LaTeX
insertion and appendix, and `results_final/` for the primary handoff.
Earlier exploratory runs are retained in separate directories and are not
substituted for the final frozen result.
