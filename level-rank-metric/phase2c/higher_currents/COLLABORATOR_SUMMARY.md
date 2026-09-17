# Higher-current experiment: collaborator summary

15 September 2026. The parallel Phase 2c experiment now has an explicit physical positive sampling construction, rather than a replacement classical Gaussian current field. Full derivations and reproduction commands are in [REPORT.md](REPORT.md).

**Three objects must remain distinct:** ordered CAR current correlators; Born outcomes in a chosen Hermitian measurement sector; and the mixture of those outcomes across independently initialized neural projectors.

The positive law uses the actual archived O9 FeatureNetwork to generate an occupied rank-three subspace of eight modes. A fixed Fourier basis supplies commuting occupation measurements. Conditional on the neural projector, Born probabilities are its principal minors, a projection determinantal point process. Sampling all colors and channels independently conditional on that projector gives a positive law; averaging over the specified neural Gaussian weights supplies the neural prior mixture. We sampled 4,096 actual neural initializations at each hidden width eight and 32, with 32 Born shots per network and channel counts two, three, and eight. Repeated shots were never counted as independent networks.

**The main new conclusion is a correction to unconditional channel scaling.** Let $u_\theta$ be the occupation probability at the measured site for initialization $\theta$, $s_\theta=u_\theta(1-u_\theta)$, and $\overline s=\mathbb E_\theta s_\theta$. A normalized common Pauli charge $Z$ has zero mean and unit variance across the neural mixture, with

```math
\kappa_4(Z)=\frac{\mathbb E_\theta[s_\theta(1-6s_\theta)]}{2K\overline s^2}
+\frac{3\operatorname{Var}_\theta(s_\theta)}{\overline s^2}.
```

Here $K$ is channel count and $\kappa_4$ the classical fourth cumulant. The second term survives increasing $K$ when channels share the initialized projector. It was $0.13510\pm0.00454$ and $0.14824\pm0.00504$ for the two hidden widths, with uncertainties over initialization. Conditional inverse-channel scaling remains correct. The unconditional law can approach a variance mixture of Gaussians instead of one Gaussian. At $K=8$, inclusion of this term changes the predicted fourth cumulant from negative to positive, supported by fresh measurement samples.

**The positive-level ordered chiral calculation is also checked.** Explicit finite-mode Fock matrices and independent fermionic Wick loops agree to $2.23\times10^{-16}$. At cutoff 128 the selected second, third, and fourth moments agree with continuum expressions to relative error below $5.74\times10^{-12}$. In the convention $[T^a,T^b]=if^{abc}T^c$ and positive double pole, the cubic is $-iKf^{abc}A_{12}A_{23}A_{31}/2$, where $A_{ij}=1/(z_i-z_j)$. This sign follows directly from the simple-pole OPE. The old positive cubic sign belonged to the negative-level commuting sampler. The reduced squared cubic invariant remains $2N/K$. The connected separated-point fourth tensor still reduces to two products of $f$ tensors; its sign reverses relative to the discarded sampler.

**Classical skewness is not this ordered cubic.** The common embedded Pauli charge has zero third cumulant by color exchange symmetry. Nevertheless its three noncommuting Hermitian spin components have an imaginary ordered cubic. We measured the Hermitian imaginary part of that product on separate copies, obtaining the predicted nonzero result. This supplies positive estimators for complex quantum products without asserting simultaneous real spin values. Mixed third and fourth cumulants of commuting site occupations were also derived from the counting determinant and checked independently against a four-outcome probability law.

**There is a small measured learning consequence.** On the fixed Hardy sea, compare the same embedded Pauli charge at $K=2$ and $K=3$, with fixed Gaussian detector noise of standard deviation 0.35 and unit total variance. Means, covariances, and third moments coincide. Exact Gaussian MMD squared is $1.9364\times10^{-5}$; the independent 1,000-per-class permutation test fails to distinguish them, with probability 0.966. That negative result is retained.

A predeclared fourth Hermite feature predicts the channel-count label. Four independently fitted squared-loss regressions give held-out risk reductions from $0.00024352$ to $0.00031988$, mean $0.00027894$. The exact affine-feature population reduction is $0.00030082$. Degree-at-most-three polynomial features have zero population target covariance. This is a resolved higher-moment learning effect for a specified physical measurement task, not evidence for conformal-block compression.

Thirteen mathematical tests pass. Actual smoke and main Progress Relay connections and bounded shutdown were verified; viewer display remains unconfirmed. Source, protocol, output hashes, independent initialization summaries, probability laws, and figures are saved under `results/main_v1`.

These measurements use a filled finite CAR state. They do not by themselves specify the other Phase 2c vacuum-contraction readout, nor show that O9 training discovers a block-optimal projector. The shared geometry is useful, but the state, measurement, target, and channel-sharing convention are indispensable parts of any ML interpretation.


## Completed fresh-neural follow-up

The follow-up now tests the fourth feature on the actual O9 initialization mixture, rather than only the fixed Hardy sea. Four repeats use 32,768 training networks and 131,072 fresh held-out networks in total, with eight and 16 shots per network respectively. Training and test seeds are disjoint across classes and repeats. Detector noise remains 0.35; only the old saved initialization list supplies the fixed normalization.

The held-out squared-risk reductions are 0.00015767, 0.00008980, 0.00024997 and 0.00020552. Their mean is **0.00017574**, with between-repeat standard error 0.00003429. Shot dependence is handled by network-cluster errors. The second repeat alone does not clear two standard errors, so we claim an aggregate small benefit, not separately significant improvement in every repeat. Exact moments of the saved finite reference mixture give optimum 0.0001938906; this is not exact integration over all network weights.

Another 8,192 fresh networks support a mixed two-site ordered-current experiment. Direct reduced Fock densities agree with the derived third and fourth formulas to 1.05e-17. Two independent positive Born shot groups per network estimate the connected tensor without substituting exact pair products. At channel count two, the mixed cubic's imaginary part is −0.00547913 versus −0.00547956 predicted; the fourth connected moment is 0.00191442 versus 0.00191482 predicted. The fourth includes an initialization-variance contribution approximately 0.0001952, again independent of channel count. These are finite-site Hermitian current densities, explicitly distinct from separated continuum chiral correlators.

See [NEURAL_FOLLOWUP.md](NEURAL_FOLLOWUP.md) for derivations, all results and reproduction. Twenty mathematical tests now pass. The follow-up smoke connected but did not confirm terminal flush; the full follow-up did not connect or confirm flush within the bounded checks. Computations completed and are preserved; remote delivery for these runs remains unverified.
