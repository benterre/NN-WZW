# Collaborator handoff: multirank finite WZW architecture design

The complete report is [REPORT.md](REPORT.md). Exact recipes, numerical arrays, scripts, protocols, failures and commands accompany it. This work continues commit 293b780 without resetting it, uses CPU only, and leaves WZW.tex unchanged at SHA256 88905fdab37128aa4c4dde48e0ea8fed6f21a7dfc730ad7ccbf6577e6333e91b.

The principal conclusion is stronger than the previous two-representation benchmark: **architecture choice depends jointly on the physical task, derivative content, group multiplicities, finite readout, spectral law, regulator, estimator and optimizer**. The following distinctions now have executed evidence.

## Results that generalize

1. All 29 requested ordered pairs were executed. The 14 core/control pairs have complete current/stress polynomial constructions and rank-aware selected banks. The 15 extension pairs have exact Cartan reductions through connected fourth moments, reaching parent SU(24). Extension sectors are not claimed as full off-diagonal/stress banks. Registry and readout hashes are in [algebra/results/registry.json](algebra/results/registry.json).

2. For any physical diagonal generators, tensor replication multiplies every positive-root power tensor by $k^2$. The Cartan two-current inverse-width coefficient therefore obeys the exact $k^2$ law under identical independent species laws. The old factor nine is its $k=3$ instance. Scalar higher tensors transform differently, so arbitrary higher current cumulants do not all obey this ratio.

3. At a fixed active-ghost feature budget, widths proportional to absolute root weights attain the Cauchy–Schwarz lower bound. Parent root replication amplifies the optimal nonzero bias coefficient by $k^4$. This exact restricted-class resource theorem differs from the asymptotic conditional-estimator work law and from raw-noise cost. All 232 conditional allocation cases were executed.

4. Positive even scalar feature moments for real derivative order $d$ have a unique global optimum $\alpha=d$. This is not a neural-depth theorem. A ghost real projection has optimum $d+1/2$ only under the derived origin condition. Separated complex composite objectives require their actual coefficient vectors.

5. The main-bank large-width optimum drift is predicted from exact coefficient derivatives:

```math
\alpha_A(m)=1.0462542756269-0.8652897454553/m+O(m^{-2}),
\qquad
\alpha_B(m)=1.0397923410565-2.6529063093659/m+O(m^{-2}).
```

Here $m$ is features per pool. Six withheld widths verify the predicted remainder. At literal infinite width all alpha choices have zero width bias; these are minima of the leading coefficient norm.

6. Genuine Gaussian matrix depth preserves joint elementary covariance but changes higher moments by explicit chi-squared multipliers. There are 98,304 actual random-depth networks. A function-law-preserving graph refactorization leaves statistics unchanged. A nonlinear spatial activation control changes the kernel and is explicitly rejected as a matched-kernel family.

## A finite lift works algebraically, but fails as a blanket improvement

The parent coset stress and embedded physical Sugawara stress agree in the simple physical quotient, not as finite auxiliary polynomials. Their midpoint removes every cubic inverse-width $TT$ recipe in eight completed pair checks. The new $TT$ degree is two; the leading $1/m$ correction generally remains.

At alpha 1.04 and width 8192, the original parent full-bank RMS is 0.00866797 for coset, 0.00871215 for midpoint and 0.00926233 for physical Sugawara. With fresh positions but the **same 52 components and same metric**, these become 0.00950278, 0.00963180 and 0.01001513. Additional fresh generator patterns also worsen. The midpoint improves $TT$ while worsening $TJJ$. Finite-cutoff Ward error and width-only error rank the lifts differently.

The exploratory paired raw test gives a much larger empirical midpoint $TT$ variance; its population-variance bound is too loose to certify the ratio. Do not turn the exact degree cancellation into a learning or stochastic-cost claim.

## Raw covariance substantially changes feasibility

The exact conjugated calculation supplies the full eight-real-dimensional covariance of four Cartan products, including cross-position terms. It also computes the covariance removed by conditional integration. The full original 104-dimensional covariance remains unresolved, but complete-bank positive bounds and full empirical matrices were produced.

The principal trace alone, divided by the original full-bank denominator 104, is 171.52242 for A and 6749.63849 for B at infinite width. Consequently independent raw sample means require at least **19.06 million A or 749.96 million B networks** for RMS sampling uncertainty 0.003. These counts are necessary, not sufficient, and concern the stated raw estimator. They are not claims about every variance-reduced estimator.

At alpha two and width 8192, the tiny frequency band [0.03,0.045] occurs in about 0.0001163 of parent networks but carries 96.05% of the centered second moment. New literal samples reproduce the ordinary-alpha covariance but dramatically miss the alpha-two variance. Finite moments exist; rare-event coverage is the issue.

A correctly weighted radial proposal, with amplitudes/angles integrated analytically, resolves the dominant eighth-feature term. Four independent batches of 262,144 draws achieve observed relative error at most $3.31\times10^{-6}$ and valid simultaneous Hoeffding intervals of about 1.04% relative radius. This preserves the target architecture and certifies that integrated term, not the entire raw-bank law.

At a cutoff where both Gaussian readouts satisfy the same continuum RMS budget below 0.00025, the raw Cartan covariance alone requires at least $1.61\times10^{28}$/$6.46\times10^{29}$ independent Gaussian-limit draws for sampling RMS 0.001. The alpha-two raw variance coefficients scale as damping powers -4, -8, -14 and -20; absolute excess control requires width growing faster than the inverse eighth damping power. The chiral width-bias path is not a raw uncertainty budget.

The refined raw Cartan design searches every integer width through 65536, bounds larger widths, and distinguishes raw MSE from conditional MSE and full-bank bias. At a $10^8$ total-feature budget the attained designs are approximately alpha 0.3421/width 8 for A and 0.3275/width 5 for B. They are analytic designs, not executed million-network runs.

## Useful positive designs, with restricted optimality claims

For a specified positive two-derivative task, the best power family gives objective 343.2303. A positive two-component radial mixture gives 200.2978, versus the variational lower bound 198.7291. The power optimum has a global interval enclosure [0.497,0.502]; the mixture is 0.789% above the lower bound.

For the original nonlinear physical bank, both alpha tails are proved coercive, so a finite minimum exists. Its interior global minimizer/uniqueness is not certified. Constrained species/width selection, frozen before validation, improves fresh width bias from 0.086915 to 0.085080 for A and from 0.299985 to 0.197013 for B at their separate fixed feature budgets. Some sectors worsen. These are attained numerical designs, not global optimality or matched-noise compression claims.

A positive-architecture minimax theorem shows that no iid cosine/uniform-phase/independent-amplitude design cancels both coincident and distant-cluster leading scalar fourth cumulants. The best worst correction is $12L_0^2/(5m)$, attained by an explicit three-point amplitude law with fourth moment $8/5$. The Gaussian-amplitude subclass has optimum $8L_0^2/m$. Signed estimator subtraction, changed positive architecture and changed finite lift remain different interventions.

## Regulator and learning conclusions

Two distinct cutoff paths preserve the original ranking reversal. In the frozen six-cell selection domain, absolute minimax alpha is 0.18, whereas relative-regret choices are 0.40/0.38. These are numerical finite-domain selections, not regulator-independent optima.

Exact rational power bounds establish sufficient width growth across alpha interval [-0.2,1.2]. At sufficiently small cutoffs both A and B attain common continuum RMS below 0.00025 in the original bank, but the sufficient analytic width is enormous. These values are not simulated networks. Raw Hermitian variance has its own divergent joint limit, so vanishing chiral width bias does not establish practical sampling.

The literal response-learning task trains **four normalized amplitude-shape parameters**, preserving every elementary covariance. It uses finite Fourier fields, fixed physical maps, 128 training networks, 512 fresh networks and 12 complete repetitions per arm/optimizer/model: 240 fits. All pass the empirical improvement gate. Preconditioned fits recover the teacher parameters to numerical precision.

This task provides paired teacher responses to the same input randomness, stronger supervision than quantum mean labels. No alpha comparison passes the conservative 5% multiple-comparison threshold; the strongest ordinary result has adjusted probability 0.05078. True output-kernel drift, gradient noise and all-phase cost were independently corrected/replayed. Complete transported-coordinate trajectories agree as required.

Analytic population-response envelopes strengthen the recovery conclusion under an explicit $10^{-14}$ parameter-enclosure assumption: all A arms have evaluated bounds below $2.38\times10^{-14}$, three B arms below $1.38\times10^{-9}$, while B bank-bias remains inconclusive. This is a rigorous inequality with qualified numerical evaluation, not interval-certified training or an alpha ranking.

A separate three-parameter population-mean experiment uses an actual sampled finite-frequency conditional current forward pass. The initially clipped Gauss–Newton optimizer failed its descent check; its data are retained as failed optimization. The bounded least-squares repair uses fresh seeds and the same target/law family. The repaired 144 fits all converge and lower sampled training loss. Every perturbed-start fit improves its independently integrated fresh population mean, but canonical-start group means worsen for all six model/alpha cells. A separate 12-fit exact-quadrature reference improves alpha-zero fresh MSE by 35.25%; alpha 0.48 still worsens by 11.41% without sampling noise. This separates finite-sample fitting error from restricted-family/position-transfer error. Full group tables and valid fresh-mean uncertainty checks are in [noise/REPORT.md](noise/REPORT.md). Its within-representation Gaussian targets are not equated across A/B. This radial-amplitude experiment changes elementary covariance; matching selected Cartan means does not prove preservation of the full current algebra or stress Ward relations.

## Effective interactions and the remaining scientific boundary

Finite cumulants define a characteristic-functional expansion on the positive covariance support. They do not automatically define a positive local field theory. Explicit unused-probe checks demonstrate failure of finite-width clustering, repeated-feature Fourier support incompatible with a regular finite local derivative vertex, ghost origin dependence, and violations of finite-regulator physical radial Gram conditions. Auxiliary positive sampling and continuum quotient unitarity remain different statements.

What is invariant under same-theory replacement is the appropriately transported continuum current algebra in the physical simple quotient. Finite laws, finite current/stress readouts, raw noise, optimizer geometry and cost need not be invariant. The direct realizations dominate the tested equal-feature bias designs; universal computational superiority has not been proved.

The most substantial remaining questions are tight full-bank raw stress covariance, global composite-alpha classification, and a practical A/B learning comparison with a common controlled continuum target. Each received a derivation, executed experiment or explicit reduction/obstruction; none is marked solved by software tests alone.

Use [REPRODUCING.md](REPRODUCING.md) and the per-workstream handoffs to continue. Reports identify superseded runs and exact next interfaces. Numerical completion and remote terminal flush are separate; intermittent Progress Relay protocol rejection remains unresolved, and viewer display is not claimed.
