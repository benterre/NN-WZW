Quick update on the handoff work while you are token-limited. We have now closed several of the tasks from the Phase 2/Phase 4 handoff and, importantly, isolated the remaining Phase 2 dependency much more sharply.

## 1. Phase 4 / higher-current-moment task is closed

I verified the saved Phase 2c higher-current evidence rather than rerunning the full campaigns.

All **47 saved hashes match** the recorded evidence.

The finite-CAR higher-current program now has the pieces originally requested in Phase 1:

* explicit positive O9 initialization / Born-measurement law;
* complex ordered current observables;
* independently derived third- and fourth-current moments;
* real/Hermitian measurable sector for MMD/distributional comparison;
* chiral correlator residuals kept separate from real-law diagnostics;
* invariant cumulants estimated from independent neural draws;
* shared-initialization fourth-cumulant correction;
* a small prediction benefit from a learned fourth-order feature.

The cubic sign is also consistent with the rebuilt CAR convention: it flips relative to the old commuting sampler together with the affine double-pole sign.

So I am treating this gate as

$$
\boxed{\texttt{PHASE4\_HIGHER\_CURRENT\_MOMENTS\_CLOSED\_FINITE\_CAR}}.
$$

Scope is deliberately narrow:

> this closes the requested higher-moment program for the declared finite CAR/O9 positive measurement model and for the positive-level ordered-current benchmarks. It does **not** claim a classical positive random field reproducing the full chiral WZW theory, an infinite-width theorem, or improved conformal-block learning.

No further large Monte Carlo campaign is needed for gate closure.

---

## 2. The finite-dimensional branching construction is also closed

I built and checked the relevant \(SU(6)\) branching tensors for the charged block construction.

For the \(\Lambda^2\) sector the decomposition is exact:

$$
15 = 9 + 6,
$$

with the two branches orthogonal and complete to approximately

$$
4.4\times10^{-16}.
$$

So the finite-dimensional representation theory itself is not the problem.

This confirms that the previously identified branching

$$
\Lambda^1(\mathbb C^2\otimes\mathbb C^3)
\supset
(\mathbf2,\mathbf3)
$$

and

$$
\Lambda^2(\mathbb C^2\otimes\mathbb C^3)
\supset
(\mathbf3,\bar{\mathbf3}})
\oplus
(\mathbf1,\mathbf6)
$$

is implemented correctly.

---

## 3. The naive charged local-wedge readout is now ruled out

This was the main new finding.

The first attempt at the charged amplitude initially vanished because I had accidentally used the same decomposable \(\Lambda^2\) vector twice, so \(\beta\wedge\beta=0\). After fixing that and allowing distinct external vectors, the result became decisive.

The resulting charged amplitude is **exactly proportional to \(x\)** and has the **same \(x\)-dependence in both channels**.

Numerically,

$$
\frac{\mathcal A_1(x)}{\mathcal A_2(x)}
=
1.00000000
$$

for all tested \(x\).

But the certified \(SU(2)_3\) KZ system requires the two channels to differ by

$$
x^{(+0.1)-(-0.3)}
=
x^{0.4}
=
x^{2/5}.
$$

So the local wedge-vertex construction cannot reproduce the conformal block.

This is not a numerical failure. The representation-theoretic reason is Schur-type: the finite-dimensional equivariant branching tensors only know the **global representation data**, so within each irreducible branch they can supply only constant channel factors. They do not contain the affine \(L_0\) propagation responsible for different KZ exponents.

I am therefore treating the failed ansatz as a genuine no-go:

$$
\boxed{\texttt{LOCAL\_WEDGE\_CHARGED\_READOUT\_NO\_GO}}.
$$

That is useful closure: we should not revisit this ansatz with more fitting or optimization.

---

## 4. What the failure teaches us

The charged conformal block needs more structure than

$$
\text{external finite-dimensional branching tensors}.
$$

It needs

$$
\boxed{
\text{global representation tensor}
+
\text{affine intermediate module}
+
L_0\text{ propagation}
+
\text{descendants}.
}
$$

In particular, if \(\Pi_\lambda\) projects onto the relevant intermediate affine module, the channel block should be constructed schematically as

$$
\mathcal F_\lambda(x)
=
\langle v_{\rm out}|
\mathcal V_4(\infty)
\mathcal V_3(1)
\Pi_\lambda
x^{L_0-h_1-h_2}
\mathcal V_2
\mathcal V_1
|0\rangle.
$$

Then the leading behavior is automatically

$$
\mathcal F_\lambda(x)
\sim
x^{h_\lambda-h_1-h_2},
$$

which is exactly the ingredient absent from the local wedge amplitude.

For the two \(SU(2)_3\) channels we must recover

$$
-3/10,\qquad +1/10,
$$

and hence

$$
\frac{\mathcal F_1(x)}{\mathcal F_0(x)}
\sim
x^{2/5}.
$$

That should be the first hard gate of the replacement construction.

---

## 5. Revised status of Phase 2

I would not call Phase 2 failed.

The correct status is:

$$
\boxed{
\text{Phase 2 has identified and falsified the wrong charged readout.}
}
$$

The remaining dependency is now very precise:

> construct an **affine-sewn charged CAR conformal block**, rather than a finite-dimensional local wedge amplitude.

Everything upstream remains intact:

* positive-level CAR current algebra;
* common \(SU(2)_3\times SU(3)_2\times U(1)\) Fock embedding;
* certified KZ systems;
* certified level-rank block pairing;
* Phase 2b coefficient-geometry analysis;
* neutral O9 training result from Phase 2c;
* Phase 4 higher-current closure.

The unresolved path is now:

$$
\boxed{
\text{affine channel projector}
\rightarrow
L_0\text{ propagation}
\rightarrow
\text{descendant sewing}
\rightarrow
\text{charged CAR block}
\rightarrow
\text{neural finite-subspace approximation}.
}
$$

---

## 6. One conceptual correction to the neural story

The failed charged readout also clarified how we should interpret \(P_\theta\).

A generic learned CAR projector preserves the CAR algebra exactly, but it does **not** automatically preserve the full WZW conformal structure or KZ equations.

So I think the clean interpretation going forward is:

$$
\boxed{
\text{the full CAR/Fock theory is the exact WZW object;}
}
$$

$$
\boxed{
P_\theta\text{ is a trainable finite-resource approximation/compression of selected physical observables.}
}
$$

That is stronger conceptually than claiming every learned finite subspace is itself an exact WZW model.

The ML task then becomes:

> can a learned finite one-particle subspace approximate a fixed exact WZW conformal block more efficiently than the canonical truncation?

That is the right downstream question once affine sewing is in place.

---

## Current gate table

$$
\begin{array}{ll}
\text{P0 commuting-stochastic obstruction} & \checkmark\\
\text{CAR positive-level currents} & \checkmark\\
\text{common level-rank Fock theory} & \checkmark\\
\text{certified KZ block pairing} & \checkmark\\
\text{Phase 4 higher-current moments} & \checkmark\\
\text{finite branching tensors} & \checkmark\\
\text{local charged wedge readout} & \textbf{NO-GO}\\
\text{affine-sewn charged CAR readout} & \textbf{next}\\
\text{charged neural training} & \text{waiting on sewing}
\end{array}
$$

So the handoff tasks that are genuinely closed are now well separated from the one remaining mathematical construction.
