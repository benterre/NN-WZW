# Second Gaussian-Poisson control

The second control is exact under its stated boundary assumptions. It reduces variance in the weak cubic-phase toy and increases it at stronger coupling. It has not been added to the WZW production estimator.

## Derivation from the Gaussian NN measure

Let $q$ denote the whitened network weights, $S_0=q^Tq/2$, and $L_0=\Delta-q\cdot\nabla$. The metric observables are quadratic forms $Q_A=q^TAq$ and $Q_B=q^TBq$. Their matrices are complex symmetric; these products do not use complex conjugation. Define

```math
C=2\operatorname{tr}(A)B+2\operatorname{tr}(B)A+4(AB+BA),\qquad
f_0=-\frac{Q_AQ_B}{4}-\frac{q^TCq}{8}.
```

Direct differentiation gives $L_0f_0=Q_AQ_B-E_0$, where $E_0=\operatorname{tr}(A)\operatorname{tr}(B)+2\operatorname{tr}(AB)$. This expectation follows from the finite Gaussian network measure.

The leading Wess-Zumino action of the direct tangent field is cubic,

```math
W=k\Gamma_3=\frac{k}{6\pi}\sum_{\text{oriented faces }(i,j,l)}
\det(u_i,u_j,u_l).
```

Each determinant is linear in each of the three coordinate channels. Whitening acts only on spatial indices. Thus $W$ is homogeneous of degree three and harmonic. At fixed regulator, $u$ scales as $k^{-1/2}$ and $W$ scales as $k^{-1/2}$.

Write $R_A=\nabla W\cdot Aq$, and define $R_B,R_C$ in the same way. The leading residual of the first control is

```math
P=i\nabla W\cdot\nabla f_0=P_5+P_3,\qquad
P_5=-\frac{i}{2}(Q_BR_A+Q_AR_B),\qquad
P_3=-\frac{i}{4}R_C.
```

For the metric operators, $A$ and $B$ act with the same spatial matrix in each coordinate channel. Then $R_A,R_B,R_C$ remain trilinear. Consequently $\Delta P_3=0$ and $\Delta^2P_5=0$. Euler's identity gives

```math
f_1=-\frac{P_5}{5}-\frac{P_3}{3}-\frac{\Delta P_5}{15},
\qquad L_0f_1=P.
```

This expression does not apply to arbitrary matrices that mix the three coordinate channels. A test with such a matrix gives a nonzero residual and rejects that extension.

For the full complex action $S$, integration by parts gives $\langle L_0f\rangle_S=\langle(\nabla S-q)\cdot\nabla f\rangle_S$. Hence

```math
O_{\mathrm{imp},2}
=O_{\mathrm{imp},1}-P+(\nabla S-q)\cdot\nabla f_1
```

has the original expectation when the boundary flux vanishes. The imaginary score is required. The Haar density vanishes at the true boundary of a principal exponential chart; clipped walls do not have that exact property. A production application would need the actual finite measure and its boundary behavior. The toy below has Gaussian decay on $\mathbb R^3$, so its polynomial boundary terms vanish.

## Independent cubic toy

The test measure is $S=q^Tq/2+i\eta xyz$, with $A=aI_3$, $B=bI_3$, $a=1+0.2i$, and $b=0.7-0.35i$. This is a three-variable integration problem, not a WZW ensemble. With $r^2=q^Tq$ and $W=\eta xyz$, direct differentiation gives

```math
P_5=-3iab\,r^2W,\qquad P_3=-15iab\,W,\qquad
\Delta P_5=-54iab\,W,\qquad
f_1=\frac{iab}{5}W(3r^2+43).
```

The weak-coupling protocol fixed four couplings and three Gauss-Hermite orders before comparison. The stronger extension separately fixed $\eta=1,2,4$. It integrates $y,z$ analytically at fixed $x$. For $t=\eta x$ and $D=1+t^2$, the conditional partition is $D^{-1/2}$; the covariance has diagonal entries $D^{-1}$ and off-diagonal entry $-it/D$. The raw conditional moment is

```math
\mathbb E[Q_AQ_B\mid x]
=ab\left[x^4+\frac{4x^2}{D}+\frac{8-4t^2}{D^2}\right].
```

The remaining nonoscillatory integral uses Gaussian-weighted interval quadrature at orders 384, 768 and 1152 on $[-12,12]$. The omitted raw-numerator tail is bounded by $6.3\times10^{-29}$. Independent finite Gauss-Hermite rules compute the polynomial variance integrals at orders 8 and 12.

The reported variance is the complex self-normalized ratio influence variance,

```math
V_O=\frac{\mathbb E_+\!\left[|O-\mu|^2\right]}
{|\mathbb E_+[e^{-iW}]|^2}.
```

The phase denominator is included. The variance integral is nonoscillatory because the phase has unit modulus.

| $\eta$ | Mean phase | $V_{\mathrm{first}}/V_{\mathrm{second}}$ |
|---:|---:|---:|
| 0.025 | 0.999688 | 246.130 |
| 0.075 | 0.997222 | 27.460 |
| 0.15 | 0.989272 | 6.931 |
| 0.3 | 0.961829 | 1.748 |
| 1 | 0.789640 | 0.145711 |
| 2 | 0.614143 | 0.034713 |
| 4 | 0.433098 | 0.008500 |

The strongest toy makes the second control about 118 times noisier than the first. Both controls also become worse than the raw observable in the three strong-coupling cases. Matching an average phase to a many-mode WZW ensemble does not establish equal estimator behavior.

![Measured variance across both frozen toy protocols](output/direct_wzw_followup/second_stein_strong_phase_v2/weak_and_strong_variance.png)

All seven expectation tests pass. The largest final identity error is $2.8\times10^{-14}$; the largest last refinement change is $1.61\times10^{-9}$, below the fixed $10^{-8}$ tolerance. Dropping the second full-score term biases the weak-coupling result by values ranging from 0.0209 to 2.048.

## Files and reproduction

`direct_wzw_second_stein_control.py` implements the explicit toy and weak-coupling protocol. `direct_wzw_second_stein_strong_phase.py` implements conditional integration and the stronger extension. Raw arrays, protocol hashes, and results are in `output/direct_wzw_followup/second_stein_toy_v1` and `output/direct_wzw_followup/second_stein_strong_phase_v2`.

```text
python direct_wzw_second_stein_control.py --output output/direct_wzw_followup/second_stein_toy_new
python direct_wzw_second_stein_strong_phase.py --output output/direct_wzw_followup/second_stein_strong_phase_new
python -m unittest test_direct_wzw_second_stein_control test_direct_wzw_second_stein_strong_phase -v
```

The six independent tests include formal differentiation of a nine-variable determinant with noncommuting complex spatial operators, a counterexample outside the channel assumption, finite differences, full complex quadrature, and agreement between direct three-dimensional and conditional one-dimensional integration. No exact CFT charge or correlator is used.

The measured variance regression is why the next production repair uses exact target-inversion pairing on existing samples. That pairing avoids a second Poisson solve and retains the signed Wess-Zumino weight.
