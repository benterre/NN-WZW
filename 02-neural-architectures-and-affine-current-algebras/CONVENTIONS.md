# Source and convention ledger

Audit date: 1 October 2026. This directory is an isolated **Wakimoto reference
audit**, not an estimator for the separately unfinished direct-action program.
The authoritative source byte hashes are in `results_final/source_manifest.json`.
The original `WZW.tex` hash is
`88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b`.
That file is read only. The user explicitly permits edits to `draft.tex`; its
original text is retained in `draft.before_audit.tex` before the focused update.
Neither legacy Python implementation is imported or edited.

| Source location (original line numbers) | Literal definition or finding | Audit convention |
|---|---|---|
| `WZW.tex:621–633,650–654` | Real cosine scalar, Gaussian amplitudes, uniform phases; annular area density | Width `m`; ordinary variance `v_b`; exact momentum normalizer `L`; `Unif_A` interpreted as an indicator |
| `WZW.tex:708–724`; `Wakimoto.py:281–292` | Derivative of cosine has a minus sign, but the displayed scalar derivative expectation/helper has a plus sign | Direct phase integration and differentiation give the **negative** derivative contraction |
| `WZW.tex:1423,1443–1456` | Positive unit ghost OPE claimed alongside raw imaginary Fourier ghost covariance; paired amplitude indexing/variance notation ambiguous | Relabel the two real ghost amplitudes `b_j,c_j`, both of variance `v_g`; distinguish raw and normalized ghosts |
| `WZW.tex:1701–1729` | Negative-convention Wakimoto readouts substituted in raw fields, then a commuting quadratic Sugawara expression | Normalize elementary fields and transport every composite coefficient; compute affine regular products |
| `WZW.tex:1781–1798` | Normal ordering equated with subtracting the overall mean | Centering, elementary Wick ordering and affine normal products are different operations |
| `Wakimoto.py:1893,1937–1974,2008` | Defaults `k=1,m=1,p_IR=0.001,p_UV=10,epsilon=0.1`; shared scalar/ghost frequencies; actual denominator `2(k+1)` | Retain this as a failing literal source control; do not call its coefficient a WZW central charge |
| `Wakimoto.py:1937–1955` | Batch-normalized product importance weights; underflow fallback to unit weights; default regulator uses module epsilon | Fresh audit samples the specified damped law directly by acceptance/rejection, with no ratio-weight bias |
| `Wakimoto_claude.py:420–445` | Raw class defaults `k=1,m=100,p_IR=0.001,p_UV=1000,epsilon=0.1`, analytic mode, denominator shift 2; independent scalar/ghost pools | A different finite joint prior from the shared-pool source |
| `Wakimoto_claude.py:598–630,634–712` | Normalized dynamics defaults `k=3,m=512,p_IR=0.001,p_UV=1000,epsilon=0.01`; full background-charge stress | Its normalized readouts agree with the audited negative-sign current sector; not equivalent to the unchanged raw plotting class |
| `same_theory/REPORT.md:§2.2` | Numerical polynomial engine drops small floating coefficients; prior report gives correct normalized stress | Evidence to check; this audit uses exact rational/symbolic coefficients and no tolerance to declare algebraic cancellations |
| `same_theory/finite_annulus/CONVENTION_LEDGER.md:§§3–6` | Separates literal finite moments, conditional Wick estimators and Gaussian-limit U-statistics | Independently verify elementary integrals and finite moments; retain same-feature terms and shared-pool effects |

Paths beginning `same_theory/` above are relative to
`level-rank-metric/`. Manuscript locations refer to the untouched original
notes and pre-update draft, not the newly inserted draft section.

## Parameter law and primary convention

For `W=p exp(i theta)`, `theta` is uniform on `[0,2 pi)` and

\[
 L=\int_{p_-}^{p_+}e^{-\epsilon_p p}\,dp/p,
 \qquad dP=e^{-\epsilon_p p}\,dp\,d\theta/(2\pi Lp).
\]

The area density is `exp(-epsilon_p |W|)/(2 pi L |W|^2)`. Amplitudes
`a~N(0,v_b)`, `b,c~N(0,v_g)` and scalar phase `eta~Unif[0,2pi)` are
independent; features are iid. A shared frequency pool is the primary
historical SU(2) finite law. Sharing frequencies never means sharing scalar
and ghost amplitudes. Each ghost pair necessarily shares its own two
amplitudes and its frequency. Independent-pool controls are explicitly labelled.

The full sums are in `WAKIMOTO_PAPER.tex`. Square roots use
`sqrt(W)=sqrt(p) exp(i theta/2)` with the sampled angle, and
`A_g=sqrt(L/(i v_g))=exp(-i pi/4) sqrt(L/v_g)`. Changing the branch of a
single feature only changes signs of its centered Gaussian coefficients;
the explicit branch is nevertheless fixed for reproducibility.

The raw elementary limits are

\[
 \partial\phi_0\phi_0\sim-\frac{v_b}{4L d},\quad
 \partial\phi_0\partial\phi_0\sim-\frac{v_b}{4L d^2},\quad
 \beta_0\gamma_0\sim-\frac{iv_g}{Ld}.
\]

With `A_b=2 sqrt(L/v_b)` and the above `A_g`, the primary fields have
`A A=-1/d^2`, `beta gamma=-1/d`, `gamma beta=+1/d`. Chiral products contain
no complex conjugate. Hermitian sampling covariance is a distinct positive
semidefinite covariance on the positive real parameter law.

## Complete readout transport

For primary sign `sigma=-1`, the raw-coordinate coefficients are:

| Readout | Coefficients on the raw monomials, in order |
|---|---|
| `e` on `beta_0` | `A_g` |
| `h` on `partial phi_0, :beta_0 gamma_0:` | `i Q A_b, 2 A_g^2` |
| `f` on `:partial phi_0 gamma_0:, partial gamma_0, :beta_0 gamma_0^2:` | `-i Q A_b A_g, -k A_g, -A_g^3` |
| `T` on `:(partial phi_0)^2:, partial^2 phi_0, :beta_0 partial gamma_0:` | `-A_b^2/2, -i A_b/Q, -A_g^2` |

Every derivative scales by its field's same constant. Every elementary
covariance used in a Wick subtraction scales by the product of the two
constants. Thus, for example, the subtraction
`:beta gamma^2: = beta gamma^2-C_gg beta-2 C_bg gamma` is transported in
full, not just its cubic term.

For ordered sign `sigma=+1`, set `beta_+=beta_-`, `gamma_+=-gamma_-`.
Then `h=i Q A-2:beta_+ gamma_+:`,
`f=i Q:A gamma_+:+k partial gamma_+-:beta_+ gamma_+^2:`, and
`T=-:A^2:/2-i partial A/Q+:beta_+ partial gamma_+:`.
All gamma derivatives, odd-gamma monomials and corresponding subtractions
transform. The physical currents/stress/correlators are identical.
Changing the ghost contraction alone while retaining the old readouts fails.

## Three expectation regimes and three orderings

1. **Literal finite networks:** average the specified positive joint prior,
   preserving repeated indices and conditional self contractions. No
   Gaussian factorization of the unconditional outputs is assumed.
2. **Gaussian limit at finite regulator:** the joint vector central limit
   theorem applies at any fixed finite list of field jets. The covariance
   is derived from the features. Shared and independent sectors then have
   the same joint Gaussian limit, since their cross covariances vanish.
3. **Continuum chiral sector:** endpoints first tend to zero/infinity at
   positive damping; damping then tends to zero at separated points. The
   scalar infrared constant is separately removed. No joint width/regulator
   limit or finite-cutoff coincident pole is claimed.

Centering only removes a mean. Elementary Wick ordering removes all internal
Gaussian contractions. Affine normal products are the regular coefficients
of current OPEs, including derivatives from Taylor expansion. Conditional
Wick ordering would remove finite-network terms and define a different
observable; it is not used for the finite-width samples here.

## Primary references and access limits

[de Boer–Fehér, hep-th/9611083v2, equations (1.1) and the following stress](https://arxiv.org/html/hep-th/9611083)
was inspected directly. Its `p q=-1/d`, `j_0=-i Q A`, `I_-=-p`,
`I_0=j_0-2:pq:`, `I_+=-:j_0q:+k partial q+:pqq:` map under
`p=-beta_-`, `q=-gamma_-` to `I_-=e`, `I_0=-h`, `I_+=f`. Its stress is
unchanged. This is an explicit basis map, not a replacement of the source.

The project's cited Di Francesco–Mathieu–Sénéchal book was verified against
the [publisher's chapter record](https://link.springer.com/chapter/10.1007/978-1-4612-2256-9_15).
The public preview exposes only pages 617–618, not the Wakimoto section.
The precise textbook Wakimoto formula could **not** be independently read
through that access; no claim of verification of its sign conventions is
made. The local bibliography does not contain either requested citation key,
and the draft's three named bibliography files are absent from its supplied
directory. Verified missing entries are supplied separately in
`WAKIMOTO_REFERENCES.bib`; no existing bibliography is rewritten.
