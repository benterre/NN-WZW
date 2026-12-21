Quick update while we are temporarily token-limited. The affine-sewing rebuild has now moved substantially beyond the failed local-wedge readout, and the key mathematical gates are closing in the right order.

## What is now closed

### 1. Local finite-\(L\) wedge/background ansatz: no-go

The previous charged readout failure has been upgraded from an implementation problem to a structural result.

For the finite-dimensional local wedge construction, every \(SU(6)\)-invariant charge-6 background yields channel amplitudes of the form

$$
\mathcal A_c(x)=s(x)\,C_c,
$$

so all channel ratios are \(x\)-independent.

But the certified \(SU(2)_3\) KZ channels require

$$
\frac{\mathcal F_1(x)}{\mathcal F_0(x)}
\sim x^{2/5}.
$$

So the finite-dimensional local branching tensors plus an invariant background can never reproduce the charged conformal block.

This is now treated as a genuine no-go, not something to fix by trying another background or output tensor.

---

### 2. The affine-module replacement works

We replaced the local wedge construction by an affine sewing engine built from:

* affine highest-weight modules;
* current-mode descendants;
* Gram/Shapovalov matrices;
* null-state quotienting;
* Ward-identity descendant couplings;
* \(L_0\) propagation through the intermediate module.

The conformal weights come out exactly from the Casimirs.

For \(SU(2)_3\), the two intermediate channels reproduce the exact exponents

$$
-\frac{3}{10},
\qquad
+\frac{1}{10},
$$

so the relative channel behavior is

$$
x^{2/5}.
$$

This is precisely the exponent splitting the local-wedge construction was missing.

The corresponding \(SU(3)_2\) channels also reproduce the exact expected exponents

$$
-\frac4{15},
\qquad
+\frac2{15}.
$$

So the missing structure has been identified correctly: it is the affine module plus \(L_0\) propagation, not another choice of finite-dimensional Clebsches/background.

---

### 3. Null states and module structure are behaving correctly

The affine module engine is working at the representation-theoretic level:

* Sugawara gives

  $$
  L_0=h_\lambda+n
  $$

  exactly on grade-\(n\) descendants;
* nulls appear at the expected integrability grades;
* the physical Gram matrices are positive on the quotient;
* the descendant spaces have the expected graded structure.

There was one implementation error in the Ward recursion — the external representation index had been placed incorrectly, requiring the source action by \(\rho^T\). After fixing that, the descendant couplings became consistent.

---

### 4. The sewn series independently reproduces KZ

This is the most important current result.

The affine-sewn series was built **without using the frozen KZ solution as input**.

When inserted into its independently constructed KZ system:

* the \(SU(2)_3\) residual is \(\sim10^{-12}\) grade by grade;
* the \(SU(3)_2\) residual is \(\sim10^{-14}\).

The leading order is also exact to \(\sim10^{-16}\).

So the sewing construction is not just reproducing the expected exponents; it is reconstructing the full KZ dynamics from the affine algebra and Ward identities.

This is the key conceptual repair of the charged block problem.

---

### 5. CAR/Fock cross-check also passes

The descendant Gram matrices produced abstractly by the affine-module engine agree **exactly** with the CAR Fock-space inner product.

That means the sewing calculation is genuinely attached to the same fermionic operator realization that fixed the original affine-sign problem.

So we now have a consistent chain:

$$
\text{CAR/Fock current algebra}
\rightarrow
\text{affine modules}
\rightarrow
\text{descendant Gram geometry}
\rightarrow
\text{sewn conformal blocks}
\rightarrow
\text{KZ}.
$$

This is a much stronger reconstruction than the earlier formal block comparison.

---

## What is still closing

### 6. Frozen level-rank pairing through the sewn blocks

The next gate is to show that the **same frozen pairing from Test One** intertwines the two independently sewn systems.

We are not allowing a new pairing to be solved from the new block values.

The ingredients are now all in place:

* independently sewn \(SU(2)_3\) block;
* independently sewn \(SU(3)_2\) block;
* fixed channel matching;
* fixed \(U(1)\) contribution;
* existing rank-2 level-rank pairing.

If this works unchanged, it will be a very strong cross-certificate that the earlier KZ-level duality map is genuinely inherited from the common affine/CAR construction.

---

### 7. Monodromy is also being hardened

The old monodromy residual was around

$$
3.7\times10^{-4},
$$

which was much larger than the other transport residuals.

The new analysis shows that the numerical residual falls exactly like

$$
O(1/n),
$$

consistent with a first-order numerical continuation artifact rather than a physical mismatch.

The goal now is to replace that numerical observation with the analytic statement that horizontality of the frozen pairing implies exact monodromy intertwining, using the refined numerics only as confirmation.

---

## Current project status

At this point the gate table is approximately

$$
\begin{array}{ll}
\text{P0 commuting-stochastic obstruction} & \checkmark\\
\text{CAR positive-level current algebra} & \checkmark\\
\text{common level-rank Fock realization} & \checkmark\\
\text{finite local-wedge charged readout} & \textbf{NO-GO}\\
\text{affine intermediate modules} & \checkmark\\
\text{null-state structure} & \checkmark\\
\text{Ward descendant couplings} & \checkmark\\
\text{SU(2)_3 sewn KZ recovery} & \checkmark\\
\text{SU(3)_2 sewn KZ recovery} & \checkmark\\
\text{CAR/Fock Gram identity} & \checkmark\\
\text{frozen level-rank sewing} & \text{closing now}\\
\text{analytic monodromy intertwining} & \text{closing now}\\
\text{charged finite-rank neural training} & \text{next}
\end{array}
$$

The important conceptual change is that the exact WZW object is now the **full affine CAR/Fock theory**.

The learned projector \(P_\theta\) should be interpreted as a finite-resource approximation/compression of that exact theory, not as a new exact WZW model for every parameter value.

That gives the ML problem a cleaner formulation:

> can a learned finite one-particle subspace approximate a fixed exact affine-sewn WZW conformal block more efficiently than the canonical Hardy truncation?

Once the frozen level-rank sewing gate is closed, that is the next experiment.

Also, the separate higher-current-moment branch remains closed at the finite-CAR scope:

$$
\texttt{PHASE4\_HIGHER\_CURRENT\_MOMENTS\_CLOSED\_FINITE\_CAR}.
$$

So we are not reopening that work.
