# Independent mathematical review of AG6

Date: 2026-09-14. Scope: the supplied archive, especially `nnwzw/geometry/higher_moments.py`, the AG6 runner, and its stored results. The source archive was not modified. This review independently derives the relevant identities; it does not treat the stored verdicts as mathematical assumptions.

## Main conclusions

1. The AG6 stochastic construction is a legitimate positive probability law on complex outputs. Its unconjugated moments reproduce the stated antisymmetric propagator. This is a new sampler relative to AG3, not merely a different statistic computed on the old sampler.
2. Its unconjugated two-current coefficient has negative sign. The claimed match to a positive-level current certificate is not established and, in the displayed conventions, is contradicted by the implemented sampler.
3. The third-order reduced color invariant is exactly $2N/K$. Its numerical confirmation across pairs is principally a Lie-algebra identity calculation. Separate Monte Carlo checks do provide evidence about the AG6 sampler.
4. The complete connected fourth tensor at distinct Cauchy probes reduces to two products of structure constants. The claimed extra $dd$ content is an artifact of using a linearly dependent spanning set. The scalar relation is geometric and exact, with $3/64$ restricted to the frozen square.
5. The prior tangent identity can be rederived for the new sampler using the Gaussian second-chaos identity. This repairs the missing same-ensemble comparison, but gives a prior-coordinate tangent kernel rather than a neural training kernel.
6. Full covariance whitening and color normalization must be distinguished. The full real covariance is singular at the frozen square. The selected six-dimensional projection can still have nonsingular covariance.

## Probability law, covariance, and level sign

Let $N$ be the dimension of the fundamental color representation, $K$ the number of independent channels, and $m$ the number of distinct spatial probes. Let $T^a$, for $a=1,\ldots,N^2-1$, be Hermitian traceless matrices with $\operatorname{tr}(T^aT^b)=\delta^{ab}/2$. Let $z_s$ denote probe $s$, and let $A_{st}=1/(z_s-z_t)$ for $s\ne t$, with $A_{ss}=0$. In the AG6 sampler, the entries of $\eta_{r,i,s}$ are independent standard circular complex Gaussian variables. It sets $\chi=\overline\eta$, $\psi=A\eta$, and

```math
J^a_s=\sum_{r=1}^K\sum_{i,j=1}^N
\overline\eta_{r,i,s}(T^a)_{ij}(A\eta)_{r,j,s}.
```

Every current has exactly zero population mean. In particular, no probability-law objection follows merely from an imaginary or negative unconjugated current moment: these currents are complex random variables. Their two distinct second moments are

```math
\mathbb E[J^a_sJ^b_t]=\frac K2\delta^{ab}A_{st}A_{ts}
=-\frac K2\delta^{ab}A_{st}^{,2},
\qquad
\mathbb E[J^a_s\overline{J^b_t}]
=\frac K2\delta^{ab}\delta_{st}(AA^\dagger)_{ss}.
```

The first is a complex pseudocovariance, not a positive covariance. The second is the Hermitian covariance. The source function `exact_projected_covariance` explicitly implements both expressions, including the minus sign. Consequently, the ordinary commuting Gaussian contractions here give the negative-level double pole in the stated Hermitian-generator convention. Checking only that the three-current tensor uses a commutator does not check this sign. Changing the constituent statistics, current convention, or underlying representation would require a new derivation; a convention change must preserve the simple pole as well as the double pole.

The earlier AG3 sampler instead used $\psi=L\eta$ and $J^a_s=\sum_r\psi_{r,s}^\dagger T^a\psi_{r,s}$, with real symmetric covariance $G=LL^T$. Its connected third tensor is $Kd^{abc}G_{12}G_{23}G_{31}/2$, where $d^{abc}=2\operatorname{tr}(T^a\{T^b,T^c\})$. This is not the AG6 prior. The AG6 runner's second-order and tangent controls call old AG1/AG3 functions and therefore did not test the new sampler's covariance and tangent directly.

## Third cumulant and color normalization

Define the real structure constants $f^{abc}$ by $[T^a,T^b]=if^{abc}T^c$. The two cyclic color traces have opposite spatial factors, and

```math
\operatorname{tr}(T^aT^bT^c)-\operatorname{tr}(T^aT^cT^b)
=\frac i2 f^{abc}.
```

Hence, with $P=A_{12}A_{23}A_{31}$,

```math
\kappa_3(J^a_1,J^b_2,J^c_3)=\frac{iK}{2}f^{abc}P.
```

For the normalized current $\widehat J=J/\sqrt K$, dividing out $P$ and multiplying each color index by $\sqrt2$ gives the reduced color tensor $\mathcal T^{abc}=i\sqrt{2/K}f^{abc}$. Since $D=N^2-1$ is the adjoint dimension and $\sum_{abc}(f^{abc})^2=ND$,

```math
\widetilde I_3=\frac1D\sum_{a,b,c}|\mathcal T^{abc}|^2=\frac{2N}{K}.
```

This is correct. It does not equal every possible full covariance-whitened cumulant norm. For arbitrary probes, the realified field covariance contains both Hermitian covariance and pseudocovariance. At the AG6 square, the eight-dimensional real probe covariance per color, for $\widehat J$, has eigenvalues $0,1/8,1/4,1/4,3/8,3/8,1/2,5/8$. Thus full whitening requires restricting to its support. The analytic projected covariance in AG6 is a separate, correctly formed real covariance.

The vanishing contraction $f^{abc}u_au_bu_c=0$ applies to a repeated color direction across three spatial slots. The full classical cumulant tensor, whose indices each contain both color and position, is symmetric. If all repeated contractions with arbitrary full-vector directions vanished, polarization would force the whole tensor to vanish. Ordinary one-dimensional projections in the full real output space can therefore retain the third-order signal.

## Fourth tensor: an exact simplification beyond the submitted interpretation

Let the four probes be distinct and define the three reversal-class spatial products

```math
p=A_{12}A_{23}A_{34}A_{41},\qquad
q=A_{12}A_{24}A_{43}A_{31},\qquad
r=A_{13}A_{32}A_{24}A_{41}.
```

The Cauchy propagator implies $p+q+r=0$. Write $C_1^{abcd}=\operatorname{tr}(T^aT^bT^cT^d)+\operatorname{tr}(T^aT^dT^cT^b)$, $C_2^{abcd}=\operatorname{tr}(T^aT^bT^dT^c)+\operatorname{tr}(T^aT^cT^dT^b)$, and $C_3^{abcd}=\operatorname{tr}(T^aT^cT^bT^d)+\operatorname{tr}(T^aT^dT^bT^c)$. Cyclicity of the trace gives

```math
C_1^{abcd}-C_2^{abcd}
=\operatorname{tr}([T^a,T^b][T^c,T^d])
=-\frac12\sum_e f^{abe}f^{cde},
```

```math
C_3^{abcd}-C_2^{abcd}
=\operatorname{tr}([T^a,T^c][T^b,T^d])
=-\frac12\sum_e f^{ace}f^{bde}.
```

Therefore the exact connected fourth tensor $Q^{abcd}$ implemented by the six-cycle sum is

```math
Q^{abcd}
=-\frac K2\left(p\sum_e f^{abe}f^{cde}
+r\sum_e f^{ace}f^{bde}\right).
```

In this expression $e$ runs over adjoint indices. This identity holds for arbitrary distinct complex probes, not only the square. There is no independent $dd$ contribution to this connected separated-point tensor. Nonzero coefficients in a least-squares expansion over the source's redundant $\delta\delta$, $dd$, and $ff$ set cannot establish such a contribution.

Let $F_1^{abcd}=\sum_e f^{abe}f^{cde}$ and $F_2^{abcd}=\sum_e f^{ace}f^{bde}$. Their Frobenius products obey $\|F_1\|_F^2=\|F_2\|_F^2=N^2D$ and $\langle F_1,F_2\rangle_F=N^2D/2$. Applying the source's color factor $4$ to $Q/K^2$ yields

```math
\widetilde I_4=\frac{4N^2}{K^2}
\left(|p|^2+|r|^2+\operatorname{Re}(p\overline r)\right),
\qquad
\frac{\widetilde I_4}{\widetilde I_3^2}
=|p|^2+|r|^2+\operatorname{Re}(p\overline r).
```

The ratio is $3/64$ at the frozen unit square. It changes with the probe configuration and scales as the inverse eighth power of a common real spatial dilation. The complete tensor is determined by the Lie bracket tensor, channel number, and probes. This does not imply that its information is determined by the scalar $\widetilde I_3$ alone for arbitrary models or comparisons.

Independent direct numerical verification used the source's six-cycle tensor, without modifying it, for $N=2,\ldots,6$ and $K=3$, on both the frozen square and the irregular complex probes $(0.2+0.1i,1.3+0.7i,-0.8+0.2i,0.4-1.4i)$. The largest elementwise discrepancy from the two-$ff$ formula was $1.78\times10^{-16}$. The irregular configuration gives ratio $0.03144933715527807$. The normalized inner product of $F_1,F_2$ was $1/2$ to floating-point precision.

## Same-ensemble tangent identity

Write $\eta=(x+iy)/\sqrt2$, where all entries of the real vectors $x,y$ are independent standard normals. Let $\xi$ collect these standardized real coordinates, and let $R_\alpha(\xi)$ denote any real or imaginary output component of the centered normalized current, indexed by $\alpha$. Every such component is a homogeneous centered quadratic Gaussian polynomial, hence lies in the second Hermite chaos. Gaussian integration by parts gives

```math
\Theta_{\alpha\beta}
=\mathbb E\!\left[\nabla_\xi R_\alpha\cdot\nabla_\xi R_\beta\right]
=2\mathbb E[R_\alpha R_\beta]
=2\Sigma_{\alpha\beta}.
```

Here $\Sigma$ is the real output covariance and $\Theta$ the prior-coordinate tangent Gram matrix. This proves the desired collapse for the actual AG6 law, including its covariance nullspace. It depends on standardized Euclidean primitive coordinates; reparameterizations or an actual network-weight tangent can differ. It is not a learning result without a parameterization and training rule.

## Statistical interpretation corrections

The source computes independent sample halves and then their cumulant inner product. Independence removes the usual positive squared-estimation-noise term, but does not make biased cumulant estimates unbiased. For a half of size $n$, the sample-centered third central moment has expectation $(n-1)(n-2)\kappa_3/n^2$. Its split inner product therefore retains the square of this finite-sample factor. The fourth estimate similarly uses a sample-centered raw fourth moment and subtracts exact identity-covariance pairings; it is not an unbiased fourth cumulant estimator. At 20,000 samples these centering corrections are small, but the label “exactly unbiased” is false. Square roots after clipping negative split estimates also introduce bias.

The stored 8.2% and 18.1% scaling deviations have no reported repeated-run uncertainty establishing that they are explained by Monte Carlo variation. The maximum of ten same-theory distances is a descriptive reference, not a calibrated test threshold or multiple-comparison guarantee. Only the first 4,000 draws are used in each MMD calculation, despite 20,000 draws being generated. The same random seed is reused between distinct theories, so inter-theory samples can be coupled and are not automatically independent as assumed by a standard two-sample U-statistic argument.

The six-dimensional projected laws are useful reduced observables, not the full current laws. A randomly chosen fixed triple of color directions is not a canonical correspondence between different adjoint spaces. Its law depends on the projection matrices beyond their covariance. Repeating independent projection designs or using a specified common embedded subalgebra would separate this design variability from architecture differences. For independent uniform color directions $u,v,w$ in $D$ dimensions, $\mathbb E|\sum_{abc}f^{abc}u_av_bw_c|^2=N/D^2$; random mixed projections lose substantial signal as color dimension grows.

## Reproduction of the independent deterministic check

From the extracted repository directory, run its existing module using the project virtual environment. The following inline calculation performs the decisive check without any stochastic simulation:

```powershell
@'
import numpy as np
from nnwzw.geometry import higher_moments as h
configurations = [np.exp(2j*np.pi*np.arange(4)/4),
    np.array([.2+.1j, 1.3+.7j, -.8+.2j, .4-1.4j])]
for z in configurations:
    a = h.propagator_matrix(z)
    p = a[0,1]*a[1,2]*a[2,3]*a[3,0]
    r = a[0,2]*a[2,1]*a[1,3]*a[3,0]
    for n in range(2,7):
        f = h.structure_constants(n)['f']
        f1 = np.einsum('abe,cde->abcd', f, f)
        f2 = np.einsum('ace,bde->abcd', f, f)
        q4 = h.fourth_cumulant_exact(n,3,z)['Q4']
        print(n, np.max(np.abs(q4+1.5*(p*f1+r*f2))))
'@ | & 'C:/Users/benja/Documents/PhD/dCFT-NN/WZW-numerics/.venv/Scripts/python.exe' -
```

No standalone runnable script or progress reporter was created for this review. All independent calculations used CPU NumPy.

## Independent review of the new verification and learning calculations

I subsequently inspected `verify_ag6.py`, `followup_checks.py`, both protocol files, `test_verification.py`, and the saved `results/validation_v1` and `results/followup_validation_v1` outputs. I did not edit these files.

The normalized fourth control is correct: the code estimates the raw fourth moment of currents divided by the square root of the channel count and subtracts the three exact second-moment products. The cyclic formula's channel exponent is zero at second order and minus one at fourth order, as required. Known zero means avoid the original sample-centering bias. The selected flattened matrix indices agree with the color and position indices used by the sampler.

The tangent calculation uses the correct Euclidean metric on independent real standard-normal coordinates. For a Hermitian quadratic matrix, its real and imaginary coordinate derivatives have the square-root-of-two factor. The code's factor of two divided by channel count in the tangent average is consequently correct. Its finite-difference check and the covariance comparison concern the same stochastic representation.

The characteristic-function implementation is exact for these traceless Hermitian quadratic matrices. If $H(t)$ denotes the real linear combination of the output matrices with coefficients given by the frequency vector $t$, then

```math
\varphi_K(t)=\det\left(I-iH(t)/\sqrt K\right)^{-K}.
```

The eigenvalue logarithm implementation is valid for real frequencies and Hermitian matrices: each scalar factor has positive real part before taking its logarithm. The embedded construction has identical nonzero matrices at fixed channel count across color ranks, so its rank-blind law at fixed channel count follows exactly, beyond the finite frequency grid used in the demonstration.

The sixth-order raw moment calculation correctly sums all permutations and gives one channel factor for every permutation cycle. If $g$ is the imaginary part of the product of the three whitened complex projected currents in the fixed square construction, its mean and second moment are

```math
\mu_K=\mathbb E[g]=-\frac{8}{5\sqrt{5K}},
\qquad
\mathbb E[g^2]=4+\frac{164}{25K}+\frac{368}{125K^2}.
```

Here the particular observable and its fixed probes matter; this is not a universal formula for any cubic feature. The variance is the displayed second moment minus the square of its mean. These formulas agree with the saved permutation-cycle coefficients and all four channel-count checks.

For balanced labels $Y=-1,+1$ identifying channel counts $K_0,K_1$, let $v_j$ be the variance of $g$ at count $K_j$, and let $\Delta=\mu_{K_1}-\mu_{K_0}$. The best affine predictor of the label from this single feature has population mean-square improvement over the constant-zero predictor

```math
1-\mathcal R_*=
\frac{\Delta^2/4}{(v_0+v_1)/2+\Delta^2/4}.
```

The code implements this correctly. The exact improvement for counts two versus three is **0.0003055277444509**, not 0.0003126473309473. The latter is the held-out empirical improvement from applying the exact population coefficients. The exact improvement for counts one versus eight is **0.0059762459959131**.

I independently recomputed the reported saved-data summaries. The trained two-versus-three predictor gives mean improvement **0.0001039861** with between-seed standard error **0.0001848638**, so its finite-training benefit is unresolved. The trained one-versus-eight predictor gives **0.0060055421** with standard error **0.0001325372**, supporting a benefit for that stronger synthetic contrast. The standard errors are across only four independent seeds; they should not be presented as confidence-interval half-widths. The largest standardized discrepancy in the independent moment and tangent validation is **3.52423685**. This is a useful numerical consistency result, not proof that every moment or covariance entry has been simultaneously covered by a calibrated confidence region.

Within each new learning experiment, fresh sequential pseudorandom draws are used for classes, training, and testing, so the old paired-sample MMD issue does not apply. Seeds are reused across different channel-pair designs; this is harmless for separately reporting each design, but those designs must not be treated as independent replicates of one effect. Held-out observations use equal class counts. The pooled per-observation error estimate includes any between-class conditional-mean difference, making it conservative relative to an exact stratified mean-variance estimate; this does not change the substantive verdict.

The auxiliary prediction problem is intentionally about channel labels in the finite Gaussian law. It demonstrates that a specified cubic feature can carry usable information despite equal normalized covariance. It does not establish neural-network training efficiency, a conformal-block target advantage, positive-level WZW realizability, or level-rank compression. The new files make those scope limits explicit. No mathematical error requiring a rerun was found in these reviewed calculations.