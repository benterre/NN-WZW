# Phase 4 closure — "actual higher-current moments"

**Verdict: `PHASE4_HIGHER_CURRENT_MOMENTS_CLOSED_FINITE_CAR`.**

This is a closure certificate for the Phase 1 Section 6 alternative
("Alternative immediate physics task: actual higher-current moments"). Every
item it requested was supplied by Phase 2c; this document records them and fixes
the scope. **No new Monte Carlo run was performed.** The saved evidence was
re-verified by hash only: all **47** files listed in
`phase2c/higher_currents/VALIDATION.json` match (0 mismatched, 0 missing).

## Requested item → where it is supplied

| Phase 1 request | Supplied by |
|---|---|
| exact positive sampling law | B1 below |
| complex current outputs / ordered correlators | B2 below |
| derived mixed third and fourth moments | B2 below |
| real/Hermitian measurable sector | B1, Born occupation law |
| MMD kept distinct from chiral-correlator residuals | Phase 2c report, separate tables |
| invariant cumulants from independent neural draws | B3, 8192 independent initializations |

## B1 — The positive law

The law is the **actual supplied O9 `FeatureNetwork` initialization law** together
with a Born measurement rule. The network's Gaussian initialization of
`(x, W_1, W_2)` induces `B_theta`, hence

    P_theta = e^{A_theta} P_0 e^{-A_theta},    A_theta = [[0, -B^dag],[B, 0]]

which is Hermitian, idempotent and rank-`m` for every parameter value. In the
fixed unitary discrete-Fourier basis `V_{jr} = L^{-1/2} exp(2 pi i j r / L)` the
one-particle occupation covariance is `C_theta = V P_theta V^dag`, and for an
occupied set `S` with `|S| = m` the exact Born probability is

    Pr(S | theta) = det(C_{theta, S, S})

nonnegative because `C_theta` is PSD, summing to one by Cauchy–Binet, and zero
for every other set size. Multiplying over the `NK` flavor copies **conditional on
the same initialized projector**, and multiplying by the Gaussian density of the
network weights, gives an explicit **positive joint initialization-and-measurement
law**. This is what "positive law" means here: a positive law over initializations
and measurement outcomes — *not* a classical probability field whose samples are
values of a chiral quantum field.

## B2 — Ordered positive-level currents

With `tr(T^a T^b) = delta^{ab}/2`, `[T^a,T^b] = i f^{abc} T^c`, and `A_{ij}` the
finite forward contraction, the derived ordered correlators are

    <J_1^a J_2^b>_c        = (K/2) delta^{ab} A_12^2
    <J_1^a J_2^b J_3^c>_c  = -(i K / 2) f^{abc} A_12 A_23 A_31
    <J_1^a J_2^b J_3^c J_4^d>_c = (K/2) [ p f^{abe} f^{cde} + r f^{ace} f^{bde} ]

with `p = A_12 A_23 A_34 A_41`, `r = A_13 A_32 A_24 A_41`.

**Cross-check against AG6, which passes.** The cubic sign here is *negative* and
accompanies the *positive* double pole; the discarded AG6 commuting sampler had
the opposite cubic sign accompanying its negative double pole. The two are
consistent under the P0 sign theorem (`sigma_k/sigma_f^2 = -1` for commuting
bilinears versus `+1` here), and the reduced squared cubic colour invariant is
`2N/K` in both, since an overall sign does not change a norm.

Four notions are kept apart and are **not** interchangeable:

1. fixed-sea continuum ordered correlators;
2. finite-regulator ordered products;
3. jointly measurable Born observables;
4. neural-initialization mixtures.

## B3 — Neural-mixture cumulants

For the shared-initialization measurement `Z`, the fourth cumulant is

    kappa_4(Z) = E_theta[ s_theta (1 - 6 s_theta) ] / (2 K sbar^2)
                 + 3 Var_theta(s_theta) / sbar^2

The **second term is an architectural mixture contribution** arising because every
flavor copy shares one initialized projector. It must **not** be absorbed into the
conditional `1/K` scaling: the first term is the conditional channel-count effect,
the second is the spread across initializations. Phase 2c measured the mixture
floor directly (0.1351 at hidden width 8, 0.1482 at width 32, initialization
standard errors 0.0045 and 0.0050).

## B4 — Measured learning consequence

The fresh-neural fourth-feature experiment (feature `g(X) = X^4 - 6X^2 + 3`,
intercept and coefficient both fitted from data; 32,768 training networks and
131,072 held-out networks, 262,144 training and 2,097,152 test shots) produced a
mean trained risk gain of `2.79e-04` against a between-repeat standard error of
`1.65e-05`. This is preserved as evidence that the measured higher-order
distinction **can affect a specifically chosen prediction task**.

It is **not** conformal-block learning, and it is not reinterpreted as such.

## Scope of the closure

The gate is closed **for the declared finite CAR/O9 positive measurement model and
for independently derived positive-level ordered-current benchmarks**.

It does **not** assert:

* a simultaneous classical probability field reproducing all chiral WZW correlators
  (P0 proved no such commuting field exists in the bilinear class);
* an infinite-width limit;
* improved conformal-block learning.

Optional future width-scaling work is labelled **`P4_PLUS`** and is explicitly
**not** a prerequisite for this closure.
