# Fresh neural-prior learning and mixed ordered current measurements

15 September 2026. This separately frozen follow-up strengthens the [initial current report](REPORT.md): it tests learning on the **actual initialized-neural mixture**, rather than only the fixed Hardy sea, and measures mixed ordered products at two distinct finite sites across independent O9 initializations.

## 1. Fourth-feature learning survives averaging over initialized networks

The physical law is unchanged: the supplied FeatureNetwork has ambient dimension eight, occupied rank three, and hidden width eight. Its projector defines a filled Slater state; a Fourier-basis occupation measurement supplies the embedded Pauli charge. The class label is $-1$ for channel count $K=2$ and $+1$ for $K=3$. The two classes have the same neural initialization law. Detector noise remains independent Gaussian with standard deviation $0.35$ before final variance normalization.

The follow-up protocol was saved before its smoke and validation runs. The 4,096 width-eight neural draws saved in the first experiment supply only a fixed normalization and a reference calculation. Every training and test network is freshly initialized, with mutually disjoint seed ranges across classes, repeats, training, test, and the mixed-current experiment.

Let $u_\theta$ be the measured site's occupation probability and $s_\theta=u_\theta(1-u_\theta)$. The fixed calibration is $\overline s=0.20885335906786776$, the saved average of $s_\theta$. Conditional on initialization $\theta$, draw independent binomial variables $A,B$ with parameters $(K,u_\theta)$ and independent detector noise $\epsilon\sim\mathcal N(0,\sigma^2)$, where $\sigma=0.35$. Observe

```math
X=\frac{(A-B)/\sqrt{2K\overline s}+\epsilon}{\sqrt{1+\sigma^2}}.
```

The chosen scale makes the saved empirical initialization mixture have exactly unit variance. Its population counterpart need not have variance exactly one because calibration uses finitely many networks. Both classes nevertheless have the same population variance, since their neural initialization laws coincide. No test data adjust this scale.

The feature is $g(X)=X^4-6X^2+3$. The learner minimizes squared error using an intercept and this one feature, with both coefficients fitted from data. Each of four independent repeats uses 4,096 training networks per class, eight shots per training network, 16,384 test networks per class, and 16 shots per test network. Thus the validation includes 32,768 training networks and 131,072 held-out networks, producing 262,144 training shots and 2,097,152 test shots in total. Each network is weighted equally within its class.

For a test network $i$ in class $k$, let $D_{ki}$ be its mean reduction in squared loss, averaging its 16 shots relative to the constant-zero predictor. The baseline squared risk is one. The reported conditional standard error is

```math
\operatorname{SE}(\widehat\Delta_R)
=\frac12\sqrt{\frac{\widehat{\operatorname{Var}}(D_{2i})}{n_2}
+\frac{\widehat{\operatorname{Var}}(D_{3i})}{n_3}},
\qquad
\widehat\Delta_R=\frac{\overline D_2+\overline D_3}{2}.
```

Here $n_k=16384$ is the number of held-out networks in class $k$, and bars denote class averages across networks. This includes the dependence of shots sharing one initialization; it does not count them as independent networks. The standard error is conditional on the fitted predictor. Between-repeat variation additionally reflects fresh training.

| Independent repeat | Held-out risk reduction | Network-cluster SE |
|---:|---:|---:|
| 1 | $0.00015767$ | $0.00005434$ |
| 2 | $0.00008980$ | $0.00004894$ |
| 3 | $0.00024997$ | $0.00005173$ |
| 4 | $0.00020552$ | $0.00005255$ |

All four point estimates are positive. The second repeat alone does not clear two standard errors. The mean is $0.00017574$, with between-repeat standard error $0.00003429$. The aggregate supports a small learned benefit, without claiming every repeat independently resolves it.

![Fourth-feature prediction on fresh neural initialization mixtures](results/neural_followup_main_v1/neural_mixture_learning.png)

For comparison, conditional binomial probabilities and Gaussian noise give exact moments through order eight for each of the saved 4,096 reference networks. Averaging those conditional moments gives the exact **saved empirical-mixture** affine-feature optimum: risk reduction $0.0001938906$. This is a reference population on the saved finite list, not exact integration over all Gaussian network weights. It is neither used to fit the validation predictor nor selected using held-out results. An independent check shows that a constant initialization probability recovers the earlier fixed-sea optimum exactly.

The narrower conclusion is now stronger: a fourth-order feature can learn the channel-count label from actual neural-prior Born data, even though class-conditional means, second moments, and third moments agree. It remains a measurement-label task. This does not show improved conformal-block prediction or training of O9's internal parameters.

## 2. Ordered third and fourth products at two finite sites

The previous experiment measured a nonzero local ordered cubic. Here we also use two distinct Fourier measurement sites, zero and one. These are regulated equal-time CAR densities, not separated continuum chiral insertions. That distinction is essential.

Let $C_\theta$ be the two-site one-particle covariance, obtained by restricting the initialized projector in the Fourier basis. Define $v_\theta=|(C_\theta)_{01}|^2$. For one channel let $S_a(j)=c_j^\dagger\sigma_a c_j/2$ be the Pauli spin density at site $j$, where $a=x,y,z$ labels Pauli matrices. Independent colors share the same covariance. Fermionic contraction gives

```math
\langle S_z(0)S_z(1)\rangle_\theta=-\frac{v_\theta}{2},
\qquad
\langle S_x(0)S_y(0)S_z(1)\rangle_\theta=-\frac{i v_\theta}{4}.
```

The second identity also follows from the exact local operator relation $S_xS_y=iS_z/2$. The mixed four-product has

```math
\langle S_x(0)S_y(0)S_x(1)S_y(1)\rangle_\theta=\frac{v_\theta}{8},
\qquad
\langle S_x(0)S_y(0)S_x(1)S_y(1)\rangle_{\theta,c}
=\frac{v_\theta}{8}-\frac{v_\theta^2}{4}.
```

The subscript $c$ subtracts pair products. The only nonzero pair partition in this color configuration connects equal colors across sites; each pair is $-v_\theta/2$.

For $K$ conditionally independent channels sharing the same initialized state, let $\widehat S_a(j)=K^{-1/2}\sum_{r=1}^K S_a^{(r)}(j)$, where $r$ labels channels. Averaging over neural initialization then gives

```math
\langle\widehat S_x(0)\widehat S_y(0)\widehat S_z(1)\rangle_c
=-\frac{i\mathbb E_\theta v_\theta}{4\sqrt K},
```

```math
\langle\widehat S_x(0)\widehat S_y(0)\widehat S_x(1)\widehat S_y(1)\rangle_c
=\frac1K\mathbb E_\theta\left[\frac{v_\theta}{8}-\frac{v_\theta^2}{4}\right]
+\frac14\operatorname{Var}_\theta(v_\theta).
```

The last term again comes from initialization mixing, now in a mixed ordered current tensor. It is distinct from classical single-charge kurtosis.

An independent Fock-space calculation builds the full 16-dimensional two-color/two-site reduced density matrix from its diagonal one-particle occupations, then evaluates the operators directly. For eight freshly initialized states the largest third/fourth discrepancy is $1.05\times10^{-17}$. The densities are positive and normalized. Tests also verify arbitrary nontrivial complex two-site covariances, independently of the O9 sample.

## 3. Positive estimators and fresh neural measurements

The two sites' occupation numbers commute. Measure both colors at both sites using their exact four-outcome determinantal probabilities, and let $Q=S_z(0)S_z(1)$ be the resulting real product. The identities above express the ordered cubic as $i\mathbb E Q/2$ and the ordered fourth raw moment as $-\mathbb E Q/4$. This is a positive measurement reconstruction of those ordered products; it is not simultaneous measurement of all spin components.

The validation uses another 8,192 fresh O9 networks and two independent groups of 128 Born shots per network. For network $i$, the group means are $q_{Ai},q_{Bi}$, and $q_i=(q_{Ai}+q_{Bi})/2$. Their product $q_{Ai}q_{Bi}$ is conditionally unbiased for the square of the pair expectation. Thus

```math
\widehat c_i=-q_i/4-q_{Ai}q_{Bi}
```

is conditionally unbiased for the one-channel connected fourth moment. No exact correlation value is inserted into this subtraction. The initialization variance is estimated by

```math
\widehat V=\frac{n}{n-1}\left[
\frac1n\sum_iq_{Ai}q_{Bi}-\overline q_A\,\overline q_B\right],\qquad n=8192.
```

This is unbiased for variance over the full initialization population, using the two independent shot groups. Negative estimates would be retained. Conditional on the saved finite list its mean is $n/(n-1)$ times that list's variance; the distinction from the finite empirical reference below is below $2.4\times10^{-8}$ in the fourth moment.

The estimate of the mixed cubic's imaginary part is $\overline q/(2\sqrt K)$, and the estimate of the full mixed connected fourth is $\overline c/K+\widehat V$.

| $K$ | Exact saved-mixture cubic, imaginary part | Measured cubic, imaginary part | Exact saved-mixture fourth | Measured fourth |
|---:|---:|---:|---:|---:|
| 2 | −0.005479563 | −0.005479132 | 0.001914817 | 0.001914418 |
| 3 | −0.004474045 | −0.004473693 | 0.001341612 | 0.001341155 |
| 8 | −0.002739782 | −0.002739566 | 0.000625106 | 0.000624577 |

Conditional cubic shot standard errors range from $1.28\times10^{-5}$ to $2.55\times10^{-5}$. For the full fourth estimate, network-cluster delta-method standard errors, including initialization variation and measurement noise, are $2.01\times10^{-5}$, $1.45\times10^{-5}$ and $7.96\times10^{-6}$ at channel counts two, three and eight. These differ from the conditional shot errors: they address inference over the network population. The initialization contribution to the fourth tensor is $0.0001952023$, independently estimated as $0.0001946299$. The mixture contribution must be added to the conditional connected tensor; subtracting pair products only inside each initialization would miss it.

## 4. Reproduction and remaining qualifications

Run from the repository root, preserving new output directories:

```powershell
.venv/Scripts/python.exe level-rank-metric/phase2c/higher_currents/followup_neural.py --output level-rank-metric/phase2c/higher_currents/results/reproduction_neural_smoke --smoke --require-connected
.venv/Scripts/python.exe level-rank-metric/phase2c/higher_currents/followup_neural.py --output level-rank-metric/phase2c/higher_currents/results/reproduction_neural_main
.venv/Scripts/python.exe -m pytest level-rank-metric/phase2c/higher_currents/test_currents.py level-rank-metric/phase2c/higher_currents/test_followup.py -q -p no:cacheprovider
```

Twenty tests pass across both current experiments. The follow-up source, helper source, protocol, O9 source and progress wrapper were saved before calculation. The protocol hashes the preserved normalization data and imported sources. All individual training/test initialization probabilities, test-network risk reductions, two-site covariances, independent shot-group means, and output hashes are saved. The learning figure was inspected visually.

Progress Relay encountered a new limitation during this follow-up. The smoke connected, but terminal flush was not confirmed within the bounded shutdown. The full follow-up did not connect during its explicit ten-second check and did not confirm terminal flush. Ordinary calculations continued as required; their results are complete. This does not erase the earlier successful connection tests, and those earlier successes do not establish remote delivery for these follow-up runs. Viewer display remains unconfirmed.

This follow-up closes the gap between a fixed-sea learning control and an actual initialized-neural-prior measurement task. It also supplies independently checked and positively measured mixed ordered third/fourth finite-site observables across initialized networks. It does not turn finite-site spin products into continuum chiral correlators, train O9's internal parameters, or establish a level-rank compression claim.
