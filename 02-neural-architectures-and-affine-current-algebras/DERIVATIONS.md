# Field-to-current-to-stress derivation

Use `A=partial phi`, `b=beta`, `g=gamma`, `d=z-w`, and `Q^2=2(k+2)`.
The executable evaluator contains only elementary contractions and complete
pairings. Affine/Ward targets enter the comparison functions afterwards.
No floating threshold is used in the symbolic calculation.

## Finite elementary integrals

The scalar uniform phase average is
`E_eta[cos(u_z+eta) cos(u_w+eta)]=cos(u_z-u_w)/2`.
Differentiating its actual feature at `z` gives

\[
 \langle\partial\phi_0(z)\phi_0(w)\rangle
 =-\frac{v_b}{2L}\int_{p_-}^{p_+}e^{-\epsilon_p p}
 e^{-i\arg d}J_1(2rp)\,dp.
\]

The minus in this expression is missing in `WZW.tex:715–724` and
`Wakimoto.py:281–292`. The two scalar derivatives give
`-(v_b/(2L)) exp(-2i arg d) integral p exp(-epsilon_p p) J_2(2rp) dp`.
The ghost amplitude average, conditional on `W`, gives

\[
 \langle\beta_0(z)\gamma_0(w)\rangle_{b,c}
 =-2iv_g W\sin(u_z-u_w),
 \quad \langle\gamma_0(z)\beta_0(w)\rangle_{b,c}
 =+2iv_g W\sin(u_z-u_w),
\]

and each same-species covariance is
`2 v_g W cos(u_z+u_w)`. Its full angular integral vanishes (the angular
harmonic has odd order while the cosine is even). It generally does not
vanish conditional on one finite frequency pool. These formulas and the
scalar formula verify the normalization in `CONVENTIONS.md` without any fit.

For `n>=1`, let `K_n` be the paper's finite Bessel factor. The normalized
scalar derivative contraction, for derivative orders `a,b` with `a+b>=1`, is

\[
 \langle\partial^a\phi(z)\partial^b\phi(w)\rangle
 =(-1)^a(a+b-1)!\frac{K_{a+b}(r)}{d^{a+b}}.
\]

For the ghost sign `sigma`, the corresponding differentiated pair is

\[
 \langle\partial^a\beta_\sigma(z)\partial^b\gamma_\sigma(w)\rangle
 =\sigma(-1)^a(a+b)!\frac{K_{1+a+b}(r)}{d^{1+a+b}},
\]

and reversed species have the opposite base sign. Both insertion-point
derivatives are independently checked with finite Wirtinger differences.
The change of variables for harmonic `h` is `x=2 h r p`, so its damping is
`epsilon_p/(2 h r)`. Same-feature products carry **one** radial law, not a
product of independently damped laws. Differentiation includes the radial
factor and moving Bessel endpoints.

## Coefficients and all nine current products

Starting with `h=a A+b:bg:` and
`f=c:Ag:+d partial g+u:bgg:`, affine closure with `e=beta_sigma` requires
`-sigma b=2`, `sigma d=k`, `sigma c=a`, `2 sigma u=b`,
and `-a^2-4=2k`. The chosen branch is
`a=i Q`, `b=-2 sigma`, `c=i sigma Q`, `d=sigma k`, `u=-1`.
Substitution is checked coefficient by coefficient in every ordered OPE.

| first/second | e(w) | h(w) | f(w) |
|---|---|---|---|
| e(z) | regular | `-2e/d` | `k/d^2+h/d` |
| h(z) | `2e/d` | `2k/d^2` | `-2f/d` |
| f(z) | `k/d^2-h/d` | `2f/d` | regular |

For `hh`, the scalar double contraction contributes `Q^2/d^2`; the
ghost double contraction contributes `-4/d^2`, independently of `sigma`.
The single-ghost contractions have canceling singular parts. For `ef`,
`beta_sigma(z) partial gamma_sigma(w)=sigma/d^2` gives the derivative
contribution `sigma k sigma/d^2=k/d^2`. Its other contractions give
`i Q A/d-2 sigma:bg:/d=h/d`. Reversed `fe` has the same central coefficient
and the opposite bracket, rather than an arbitrarily chosen positive magnitude.

### The ff cancellation, including Taylor terms

Write `f=X+Y+Z`, with `X=i sigma Q:Ag:`, `Y=sigma k partial g`,
`Z=-:bgg:`. The double-contraction pieces of `XX+ZZ` are

\[
 (Q^2-4)\frac{g(z)g(w)}{d^2},
\]

and `YZ+ZY` gives `-k[g(w)^2+g(z)^2]/d^2`. Their second pole has
coefficient `Q^2-4-2k`, and expansion `g(z)=g(w)+d partial g(w)+...`
gives the same factor multiplying `g partial g/d`. Both vanish exactly.
The single-contraction `XZ+ZX` is
`i Q[A(z)g(w)^2-g(z)^2 A(w)]/d`. The single-contraction `ZZ` is
`2 sigma[g(z)^2 b(w)g(w)-b(z)g(z)g(w)^2]/d`.
Each numerator vanishes at `z=w`; hence neither contributes a pole.
`YY` and the remaining cross terms have no contractions. This proves
regularity without suppressing numerically small coefficients.

The Cartesian basis in the paper has metric `k delta_ab/2` and bracket
`i epsilon_abc`; both are tested. With multiplicity `k` factored, the
relative-sign invariant is `Xi=+1`. The first-current mode norm is
`k delta_ab/2` under the standard compact adjoint. This alone does not
reconstruct the full Hilbert space or make auxiliary ghost states positive.

## Vacuum correlators and spectators

Complete cross-insertion pairings give zero current one-point functions,
`<ee>=<ff>=<eh>=<hf>=0`, `<hh>=2k/d^2`, and `<ef>=<fe>=k/d^2`.
The complete Cartesian two/three tensors are in the paper. In particular

\[
 \langle e_1 h_2 f_3\rangle
 =\frac{2k}{z_{12}z_{23}z_{31}}
 =-\frac{2k}{z_{12}z_{13}z_{23}}.
\]

The independent affine recursion is

\[
 G(a_1,\ldots,a_n)=\sum_{j=2}^n\frac{k\kappa_{a_1a_j}}{z_{1j}^2}
 G(\widehat a_1,\widehat a_j)
 +\sum_{j=2}^n\frac{f_{a_1a_j}{}^b}{z_{1j}}
 G(b\text{ at }z_j,\widehat a_1,\widehat a_j),
\]

with `kappa_hh=2`, `kappa_ef=kappa_fe=1` and brackets fixed by the OPE table.
It is a comparison route, not the free-field evaluator. All 27 Cartesian
three-current components are checked exactly; the nonzero expression above
is checked as a symbolic rational function of three arbitrary positions.
Four-point complete pairings agree as symbolic rational functions with
that recursion in `efef,hhef,ehfh,ffee,hhhf`. Three compact nonzero examples are

\[
 \langle e_1f_2e_3f_4\rangle
 =k^2\left(\frac1{z_{12}^2z_{34}^2}+\frac1{z_{14}^2z_{23}^2}\right)
 +\frac{2k}{z_{12}z_{14}z_{23}z_{34}},
\]
\[
 \langle h_1h_2e_3f_4\rangle
 =\frac{2k^2}{z_{12}^2z_{34}^2}
 +\frac{4k}{z_{13}z_{14}z_{23}z_{24}},
\]
\[
 \langle f_1f_2e_3e_4\rangle
 =k^2\left(\frac1{z_{13}^2z_{24}^2}+\frac1{z_{14}^2z_{23}^2}\right)
 -\frac{2k}{z_{13}z_{14}z_{23}z_{24}}.
\]

These checks probe the OPEs inside separated spectator correlations, including
mixed raising/lowering/Cartan channels. Complex phases are retained.

## Affine regular products and stress

For primary `sigma=-1`, the complete regular coefficients, expressed as
elementary normal products, are

\[
 :hh:_{aff}=-Q^2:A^2:+4iQ:Abg:+4:b^2g^2:
            +4:(\partial b)g:-4:b\partial g:,
\]
\[
 :ef:_{aff}=-iQ:Abg:-k:b\partial g:-:b^2g^2:,
\]
\[
 :fe:_{aff}=-iQ:Abg:-(k+2):b\partial g:-:b^2g^2:
                  -iQ\partial A-2:(\partial b)g:.
\]

Their weighted sum cancels the cubic and quartic monomials and gives
`-(k+2):A^2:-i Q partial A-2(k+2):b partial g:`.
The stress is therefore `T=-:A^2:/2-i partial A/Q-:b partial g:`.
In the sign-covariant form, the ghost term is `+sigma:beta_sigma partial
gamma_sigma:`. The difference between the ordinary normalized numerator and
the affine one is `-i Q partial A-4:b partial g:` in the primary convention.

The scalar/background/ghost identity coefficients of `TT` are respectively
`1/2,-6/Q^2,+1`. Differentiating `A A=-1/d^2` at both points gives
`partial A partial A=+6/d^4`; the imaginary background coefficient squares
to `-1/Q^2`, explaining its negative contribution. Summing and doubling
produces `c_TT=3-12/Q^2=3k/(k+2)`. Only then is this compared with the WZW
benchmark. The full second/first pole coefficients are exactly `2T` and
`partial T`, and each of `Te,Th,Tf` is exactly `J/d^2+partial J/d` with
no third pole. Complete pairings also give

\[
 \langle T\rangle=0,\quad \langle TT\rangle=\frac{c}{2d^4},\quad
 \langle T_1T_2T_3\rangle=\frac{c}{z_{12}^2z_{23}^2z_{31}^2},\quad
 \langle T_1J^a_2J^b_3\rangle=\frac{k\delta^{ab}}{2z_{12}^2z_{13}^2}.
\]

The `TJJ` expression independently agrees with applying the conformal Ward
operator to the computed `JJ`. Off-diagonal channels vanish. `Tef` has
coefficient `k` instead of `k/2`.

## Negative controls

The normalized literal stress is `T_pol=T_b+lambda T_g`, with
`T_b=-:A^2:/2`, `T_g=-:b partial g:`, `lambda=k/(k+2)`.
Its twice-fourth-pole coefficient is `1+2 lambda^2`, but the second pole
contains `2T_b+2lambda^2 T_g`, not `2T_pol`. Moreover its `Te` coefficients
are `lambda e,lambda partial e`, and its `Th` third pole is `-2lambda`.
Centering does not alter these nonidentity failures.

The legacy `k+1` denominator multiplies this stress by `(k+2)/(k+1)` and
gives the diagnostic `[(k+2)^2+2k^2]/(k+1)^2`; it also fails both tests.
At `k=3` these controls give `43/25=1.72` and `43/16=2.6875`, respectively.
At `k=2` the literal fourth-pole coefficient happens to equal the WZW target,
but the other poles still fail. A matching scalar coefficient is insufficient.

Omitting only the background charge gives a valid auxiliary Virasoro tensor
of `c=3`, but `Th` retains a third pole `-2/d^3` and `Tf` has `2g/d^3`.
It is not the WZW Sugawara stress. It would be incorrect to report its `TT`
Virasoro check as failing: that check passes and its current test fails.

For unnormalized literal raw fields put `kappa=v_b/(4L)` and `G=iv_g/L`.
The raw readouts have `he~2G e/d`, `ef~kG/d^2+G h/d`, and
`hh~(Q^2 kappa-4G^2)/d^2`. They do not implement the declared unit-normalized
algebra. The raw polynomial's twice-fourth-pole diagnostic is
`kappa^2+2[k/(k+2)]^2 G^2`, potentially negative. Exact raw results are retained
in `exact.json`, rather than interpreting absolute magnitudes as sign tests.
The untransported elementary-sign flip likewise gives `he=-2e/d` and
`ef=-k/d^2-h/d`, and fails the physical normalization tests.

## Scope of the bilinear obstruction

For positive ghost sign, contraction of `beta_i M_ij gamma_j` with
`beta_l P_ln gamma_n` gives central coefficient `-M_ij P_ji` and the
single-contraction matrix `PM-MP`. Summing independent copies gives
`B_M B_P=-K tr(MP)/d^2-B_[M,P]/d`. The two length-three Wick cycles give
`[-tr(MPR)+tr(MRP)]/(z12 z23 z31)` per copy. Their spectator pole agrees
with the same bracket and negative central term. These identities are checked
with independent symbolic 2-by-2 matrices, with `P` distinct from the group
dimension. For `I_M=-B_M` the bracket is standard and the level stays negative.
An overall complex rescaling cannot change `Xi=-1`; it changes the bracket
linearly and the central term quadratically. Full Wakimoto has `Xi=+1`
because it changes the ansatz itself. The bilinear statement is neither
false nor universal. It requires Wick factorization or explicit cumulant
control; centering at finite width does not provide that control.

## Regulator control and finite width

The positive-damping Bessel integral can be checked independently from

\[
 \int_0^\infty e^{-\epsilon p}J_n(2rp)\,dp
 =\frac{[(\sqrt{\epsilon^2+4r^2}-\epsilon)/(2r)]^n}
        {\sqrt{\epsilon^2+4r^2}},
\]

followed by `n-1` momentum-damping derivatives. This yields the actual
spectral `K_n`, not a WZW correlator. Finite momentum quadrature verifies
the reduction for `n=1,2,3,4`. The omitted UV tail is bounded by
`(2r)^n Gamma(n,epsilon p_UV)/(2^(n-1)(n-1)! epsilon^n)`.
The IR bound uses `|J_n(2rp)| <= (rp)^n/n!` and is
`(2r)^n r^n p_IR^(2n)/(2^(n-1)(n-1)! 2n n!)`.
Endpoint bounds are recorded for each derivative and radius. Gaussian
`TT` gives `2d^4<TT>=3K_2^2-6K_4/(k+2)`, which is a finite-regulator
diagnostic and approaches the independently derived central charge.

For the exact finite-width moment of four centered iid feature components,

\[
 E[X_iX_jX_lX_n]_m=(1-1/m)\sum_{\rm pairings}C_{ab}C_{cd}
                         +(1/m)E[F_iF_jF_lF_n].
\]

The last term uses one shared feature law, including its ordinary amplitude
Gaussian fourth moments. Independent scalar/ghost pools factor separately;
shared pools do not. `FeatureIntegral` integrates actual coefficient rows
over momentum, angle and phase and retains this term. Doubled radial/angular
orders check numerical convergence, separately from sampling uncertainty.
Fresh samples average complete amplitude pairings **conditional** on each
frequency/phase pool, with internal contractions retained. They also draw
ordinary amplitudes to compute raw-network controls on those same pools.
These are explicitly distinct from Gaussian-target U-statistics.
Fixed cutoffs give finite moments of every order, so iid block means have
finite variance; recorded standard errors and reblocking are observed
uncertainty diagnostics, not simultaneous confidence guarantees or a proof
of continuum stochastic precision. Higher sampled current/stress channels
are not certified by an independent closed finite-width integral here.
