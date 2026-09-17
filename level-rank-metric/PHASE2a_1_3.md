Quick update before you push further on **Test Two**. Tests One and Three have now moved substantially, and they sharpen what your target-direction analysis should be explaining.

## Current status

We have now completed the operator rebuild and, importantly, certified a genuine common level-rank observable.

The old commuting positive-stochastic current interpretation remains ruled out by P0, but the CAR/free-fermion rebuild works:

$$
J^a(z)J^b(w)
\sim
\frac{K\delta^{ab}/2}{(z-w)^2}
+
\frac{i f^{abc}J^c(w)}{z-w},
$$

with the Schwinger term derived directly from the fermionic representation. The same \(NK\)-fermion Fock space realizes

$$
\widehat{su}(N)_K
\times
\widehat{su}(K)_N
\times
\widehat{u}(1)_{NK}.
$$

The stress-tensor statement has also been upgraded to

$$
T_{\rm fermion}
=
T_{SU(N)_K}
+
T_{SU(K)_N}
+
T_{U(1)}
$$

in the vacuum module, using \(c_{\rm coset}=0\) together with positivity of the CAR Fock inner product.

The relevant pushed checkpoint is:

`06aacac`

## Common observable: now certified

For

$$
SU(2)_3 \leftrightarrow SU(3)_2,
$$

we now have an explicit nontrivial block pair:

$$
SU(2)_3:
\qquad
\left(
\frac12,\frac12,1,1
\right),
$$

$$
SU(3)_2:
\qquad
(3,3,\bar3,\bar3).
$$

Both conformal-block spaces have dimension \(2\), verified independently.

The two KZ systems were built separately, with no duality information fed into either side. The common \(SU(6)_1\) fermionic embedding then gives the ambient object.

The level-rank pairing \(P\) was solved from horizontality, not fitted from block values:

* solution-space dimension: \(1\);
* pairing rank: \(2\);
* KZ intertwining residuals: \(\sim10^{-16}\);
* block transport drift/error: \(\sim2\times10^{-12}\);
* minimum projective fidelity: \(0.999999999999999\);
* amplitude mismatch: \(\lesssim2\times10^{-12}\);
* phase mismatch: \(\lesssim4\times10^{-15}\).

The current verdict is

$$
\boxed{\texttt{FIRST\_LEVEL\_RANK\_BLOCK\_MAP\_CERTIFIED}}.
$$

So Test Two no longer needs to reason about a hypothetical common task. The physical target is now a continuous transported conformal-block family.

One hardening item remains: the monodromy residual is \(3.7\times10^{-4}\), noticeably larger than the other transport residuals. It passed the current gate, but we intend to refine/check its convergence separately. For Test Two, use the already frozen block family and do not retune anything around monodromy.

## Architecture status

The physical architecture family is now:

$$
\boxed{
\text{CAR/Fock algebra}
+
\text{finite one-particle subspace}.
}
$$

The old commuting CK sampler is auxiliary only.

The original learned isometry turned out to be gauge-only:

$$
P_\theta=P_0
$$

to numerical precision, so it did not change the physical one-particle subspace.

We therefore constructed a genuine trainable Grassmannian family

$$
P_\theta
=
e^{A_\theta}
P_0
e^{-A_\theta},
$$

with the trainable network generating the off-diagonal directions that mix the active subspace with its complement.

This preserves

$$
P_\theta^2=P_\theta,
\qquad
P_\theta^\dagger=P_\theta,
$$

so CAR remains exact for every parameter value.

Crucially, the tangent map has rank

$$
2m(L-m),
$$

equal to the full real Grassmannian dimension in every tested configuration. So the family is genuinely capable of moving the physical subspace, rather than just reparameterizing a basis.

## Test Three result: an oracle representation advantage already exists

At fixed one-particle rank, there is a large task-adapted approximation advantage.

The canonical Hardy truncation requires approximately

$$
m=16
$$

to reach error around \(1.8\times10^{-6}\).

A task-adapted rank-\(4\) subspace reaches

$$
\sim1.85\times10^{-8},
$$

where the error then saturates.

So the target appears to have effective representation rank around \(4\), while the canonical Hardy ordering is badly aligned with those directions.

The associated exact operation-count reductions are roughly \(33\%-60\%\), above the preregistered \(20\%\) effect threshold.

However, this is an **oracle/Eckart–Young optimum reachable by the trainable family**, not yet a subspace found by gradient training.

So the correct claim at present is:

> the trainable architecture family contains much more efficient task-adapted representations than the canonical Hardy truncation.

We have **not** yet shown that a training algorithm discovers them.

That distinction matters for how we interpret your Test Two results.

## What Test Two should now explain

Your analysis can now target a much sharper question:

$$
\boxed{
\text{Why does the physical block target require rank }16
\text{ in canonical Hardy coordinates but only rank }4
\text{ in an adapted subspace?}
}
$$

The most useful outcome would be to connect that observed representation gap to the diagnostics from Phase 1:

1. \(r_\perp\) / inaccessible target fraction;
2. target spectral mass across kernel eigenmodes;
3. ridge accessibility / ridge bias;
4. effective dimension;
5. transported regularized predictor discrepancy (M6);
6. lower-degree invariant features versus nonlinear orbit features versus the existing linear null.

In particular, if the target's spectral mass is concentrated in directions that the low-rank canonical Hardy model assigns weak or zero weight to, while the adaptive family can rotate directly onto them, that would provide the conceptual explanation for the rank-\(4\) versus rank-\(16\) result.

That would give us a very coherent chain:

$$
\text{target geometry}
\longrightarrow
\text{representation misalignment}
\longrightarrow
\text{oracle low-rank gain}.
$$

## Frozen objects you should use

Please use the exported

`TEST2_HANDOFF.json`

from the Test One campaign as the canonical interface.

It contains the frozen:

* common block observable;
* level-rank pairing;
* cross-ratio grid;
* blocked intervals;
* fixed Hardy CAR architecture;
* trainable Grassmannian architecture metadata;
* module hashes.

Please treat these read-only.

In particular:

* do not retune the physical transport using target values;
* do not change the common block sector;
* do not modify the train/test cross-ratio protocol in response to spectral results;
* use wrong-bridge/random-label controls exactly as preregistered;
* keep the linear null, lower-degree invariant baseline, and nonlinear orbit baseline separate.

## One extra diagnostic that would now be especially valuable

Because we know the oracle rank-\(4\) subspace, it would be very useful to compare the target spectral geometry against the actual oracle projector.

If practical, compute quantities like

$$
\|P_{\rm EY}y\|^2,
\qquad
\|P_{\rm Hardy}^{(4)}y\|^2,
$$

or their appropriate block/kernel analogues, and compare the dominant oracle directions to the eigenvectors selected by the Phase 1 kernels.

We are not asking you to train the O9 network. The goal is simply to determine whether the spectral diagnostics independently identify the same task-relevant directions that the oracle low-rank approximation exposes.

That would be a strong cross-certificate.

## What is no longer necessary

You do not need to spend effort deciding between Wakimoto and CK as the physical architecture. That fork has effectively been resolved by P0/R1.

Likewise, higher moments of the old commuting sampler are no longer part of the physical Test Two path; they are auxiliary only.

The relevant physical comparison is now between target geometry and finite CAR one-particle subspaces.

## Current overall picture

At this point we have:

$$
\begin{array}{ll}
\text{positive-level WZW operator algebra} & \checkmark\\
\text{common level-rank Fock realization} & \checkmark\\
\text{nontrivial common conformal block} & \checkmark\\
\text{exact transported block map} & \checkmark\\
\text{non-vacuous trainable subspace family} & \checkmark\\
\text{oracle low-rank representation advantage} & \checkmark\\
\text{why the target prefers those directions} & \textbf{your Test Two}\\
\text{whether training can actually find them} & \text{next Phase 2 step}
\end{array}
$$

So Test Two has become the explanatory bridge between the operator/CFT construction and the observed low-rank architecture advantage.

The most useful outcome is not necessarily “the dual kernels are different.” It is a quantitative explanation of **which target directions matter, which architectures expose them efficiently, and why the canonical representation wastes rank on irrelevant directions**.
