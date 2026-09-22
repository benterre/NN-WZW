# Conventions for the multirank continuation

This campaign uses the canonical independent-pool law already established in [the finite-annulus ledger](../finite_annulus/CONVENTION_LEDGER.md). It does not redefine the working manuscript. The external manuscript remains read only; its SHA256 is `88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b`. Source hashes and the latest user specification are preserved in [BASELINE_MANIFEST.json](BASELINE_MANIFEST.json).

| Symbol or choice | Meaning and restriction |
|---|---|
| $N,k$ | Physical rank parameter in $SU(N)$ and positive integer affine level |
| A, B | Direct $SU(N)_k$ and its current factor in the full $SU(Nk)_1$ parent, respectively |
| Physical quotient | Simple integrable vacuum algebra; the auxiliary Wakimoto Fock space is not that quotient |
| $m$, $S$ | Features per elementary pool, and independent neural draws; these are different counts |
| $d$, $D$ | Real directional derivative order and actual neural mixing depth; neither is recursion depth |
| $p_-,p_+,\epsilon,p_0$ | Positive momentum endpoints, momentum damping, and reference momentum; the formula below writes damping as $\epsilon$ |
| $\alpha$ | Radial-density exponent, opposite to the massless specialization of Zhang's convention |
| Scalar pools | $r-1$ independent scalar pools in an $SU(r)$ realization |
| Ghost pools | $r(r-1)/2$ independent paired pools; beta and gamma share frequencies and two amplitudes within a pair |
| Baseline amplitudes | Independent real standard Gaussians; scalar phase is uniform and independent |
| Finite readout | The transported canonical polynomial, including same-insertion and repeated-feature terms |
| Baseline stress | Direct canonical stress in A; full parent stress minus the same-parent denominator Sugawara stress in B |
| Alternative stress | Explicitly labelled interpolation between coset and physical Sugawara readouts; a changed finite observable |
| Raw covariance | Covariance of real and imaginary literal finite-network outputs; uses conjugated moments |
| Conditional covariance | Covariance after specified variables have been integrated; never called the raw covariance |
| Exact coefficients | Exact finite combinatorics and algebraic cancellations, followed by finite numerical integration unless a separate certificate is supplied |
| Main physical metric | Original SU(2) bank has 52 complex coordinates and $W=I/104$ after realification; multirank bank scales are fixed separately before selection |
| Training response task | Four shared amplitude-shape parameters, literal sampled Fourier outputs, paired teacher labels and fresh draws; stronger supervision than quantum expectation labels |
| Population-mean task | A separate finite-frequency conditional estimator with physical current readout and independently fixed mean labels |

The law is relative to $dp\,d\theta$. With $q=p/p_0$ and angle $\theta$ uniform on $[0,2\pi)$,

```math
L_\alpha=\int_{p_-}^{p_+}q^{2\alpha}e^{-\epsilon p}\frac{dp}{p},
\qquad P_\alpha(p,\theta)=\frac{q^{2\alpha}e^{-\epsilon p}}{2\pi L_\alpha p}.
```

Every field feature has compensator $\sqrt{L_\alpha}q^{-\alpha}$. The scalar has the additional canonical factor 2; the paired ghosts use the same principal complex prefactor $\sqrt{-i}\sqrt{2p}e^{i\theta/2}$. Algebra fields are $s=-i\partial\phi$, $p_{\rm gh}=-\beta$, $q_{\rm gh}=-\gamma$. Their Gaussian chiral contractions are $ss=K_2/(z-w)^2$ and $p_{\rm gh}q_{\rm gh}=-K_1/(z-w)$ at finite cutoff. The finite kernels $K_n$ are those of the preceding ledger, not silently replaced by one.

The change of variable $x=2rp$ gives Bessel damping $\epsilon/(2r)$; the doubled harmonic has $\epsilon/(4r)$. A block of repeated features has one factor $e^{-\epsilon p}$ from its probability density. Derivatives act before changing variables, so no separation-dependent damping is held constant incorrectly.

The scalar and each distinct ghost pool remain independent. The manuscript's shared scalar/ghost frequency convention is an explicitly different finite law. Elementary covariance equality does not equate their higher moments. The manuscript's expectation subtraction also remains distinct from elementary Wick ordering and affine current normal products; its missing background-charge and ghost-coefficient terms have not been silently amended.

The response-learning amplitude map uses $a_\vartheta=(a+\vartheta_1h_1(a)+\vartheta_2h_2(a))/\sqrt{1+\vartheta_1^2+\vartheta_2^2}$, where $a$ is standard Gaussian and $a,h_1,h_2$ are orthonormal odd functions defined in [finite_fields.py](learning/finite_fields.py). Scalar and ghost classes have separate two-parameter vectors. This is a new positive amplitude law preserving all elementary covariances, rather than a Gaussian law with a changed variance. Baseline Gaussian moment identities are not applied to its higher moments without rederivation.

All alpha and allocation choices are labelled by their objective: positive moments, full physical bias, worst-case regulator bias, relative regret, raw MSE, conditional MSE, or measured cost. These labels cannot be interchanged. Huge widths evaluated by coefficient formulas are not simulated networks. Endpoint error bounds, floating-point checks and statistical uncertainty are recorded separately.
