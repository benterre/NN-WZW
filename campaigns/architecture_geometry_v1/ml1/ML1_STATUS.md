# ML1 — Architecture-Induced Learning Geometry (HALTED at ML1B)

**Question.** Does provable local architectural inequivalence change learning
behaviour when semantic content is held exactly fixed?

**Outcome.** The campaign's **second predeclared stop condition fired**. ML0,
ML1A and ML1B completed; ML1C–ML1H were **not executed**. No nonlinear kernel was
substituted to rescue the null, and no MLP was used.

| | |
|---|---|
| ML0 affine current certification | **`ML0_PASS`** |
| ML1A controls | PSD **PASS**, exact-vs-direct **PASS**, diagram-automorphism invariance **PASS**, charge convention **PASS** |
| ML1B | **stop condition triggered** |
| Dual learning verdict | **`DUAL_LEARNING_GEOMETRY_NULL`** |
| Local-excursion verdict | **`LOCAL_EXCURSION_ASSOCIATION_NULL`** (undefined, not measured — see below) |

---

## ML0 — Closing the new neural pair

The generic affine-current certification was run for SU(2)_6 and SU(6)_2 with the
same settings that produced the frozen eight-theory table
(`exact_neural_covariance`, width 4096, seed 1234), by calling the backend's own
`_single_theory(N, K, args)` without invoking `run_experiment`. **No frozen table
was rewritten** (verified by hashing the backend outputs directory).

| | SU(2)_6 | SU(6)_2 |
|---|---|---|
| status | `SUN_NEURAL_AFFINE_CURRENT_CERTIFIED` | `SUN_NEURAL_AFFINE_CURRENT_CERTIFIED` |
| currents (Cartan + root) | 3 (1 + 2) | 35 (5 + 30) |
| Cartan–Cartan max error | `7.46e-15` | `2.71e-14` |
| Cartan–root max error | `9.16e-16` | `9.16e-16` |
| opposite-root max error | `3.73e-15` | `1.36e-14` |
| additive-root closure | `0.0` | `0.0` |
| Jacobi / Serre residual | `0.0` / `0.0` | `0.0` / `0.0` |
| wrong-level control | `PASS_NEGATIVE_CONTROL` | `PASS_NEGATIVE_CONTROL` |
| wrong-root control | `PASS_NEGATIVE_CONTROL` | `PASS_NEGATIVE_CONTROL` |

These meet the same current-OPE and negative-control standards as the eight
already-certified theories. AG5's primary certification and semantic bridge
remain frozen and were not recomputed.

## ML1A — The bosonic primary charge, derived not assumed

Three implemented facts in `Wakimoto_claude.py` fix the convention:

1. `T_b = -1/2 sum_j (dphi_j)^2` — canonically normalised bosons, so
   `<dphi_i(z) phi_j(0)> = -delta_ij / z`.
2. `H^a = i sqrt(k+h_vee) sum_j (alpha^vee_a)_j dphi_j + ghost terms`.
3. `a_rho = |rho| / sqrt(k + h_vee)` (docstring line 37, implemented as
   `a_rho2 = (rho,rho)/(k+h_vee)`), so the background charge **vector** is
   `Q = rho / sqrt(k + h_vee)`.

Contracting `H^a` with a vertex operator `e^{i a.phi}` gives residue
`sqrt(k+h_vee) (alpha^vee_a . a)`, which must equal the primary's `H^a`
eigenvalue `(lambda, alpha^vee_a)`. Therefore

> **`q_lambda = lambda / sqrt(k + h_vee)`**

The charge is `lambda`, **not** `lambda + rho`: the `rho` shift lives in the
background charge, not the vertex charge.

**Independent verification.** In this convention the Coulomb-gas weight
`h = 1/2 |q|^2 + Q.q` evaluates to `(lambda, lambda + 2rho) / (2(k+h_vee))` —
exactly the Sugawara weight. Checked for every primary of all ten theories: max
deviation `1.8e-15`. `|Q|^2` reproduces the implemented `a_rho2` exactly.

### The induced kernel

    K_primary(lambda, mu) = <q_lambda, q_mu> = (lambda, mu) / (k + h_vee)

Parameter-free. The exponentiated vertex-operator covariance
`exp(q_l . q_m G(z,w))` was **deliberately not used**: it needs a regulated
propagator value `G`, which is precisely the bandwidth this campaign forbids.

| theory | primaries | rank | max rank (N−1) | PSD | trace |
|---|---|---|---|---|---|
| SU(2)_3 | 4 | 1 | 1 | ✓ | 1.400 |
| SU(2)_4 | 5 | 1 | 1 | ✓ | 2.500 |
| SU(2)_5 | 6 | 1 | 1 | ✓ | 3.929 |
| SU(2)_6 | 7 | 1 | 1 | ✓ | 5.688 |
| SU(3)_2 | 6 | 2 | 2 | ✓ | 3.600 |
| SU(3)_4 | 15 | 2 | 2 | ✓ | 23.333 |
| SU(4)_2 | 10 | 3 | 3 | ✓ | 12.000 |
| SU(4)_3 | 20 | 3 | 3 | ✓ | 43.500 |
| SU(5)_2 | 15 | 4 | 4 | ✓ | 30.229 |
| SU(6)_2 | 21 | 5 | 5 | ✓ | 64.021 |

The kernel is **non-degenerate before quotienting**: rank is exactly `N-1` for
every theory, so the primary charges span the full weight space.

### Controls

* **PSD** — every kernel positive semidefinite.
* **Exact vs direct constructor** — max deviation `2.7e-15`.
* **Diagram-automorphism invariance** — the kernel spectrum is invariant under
  the `A_r` Dynkin-diagram automorphism (reversal), max deviation `3.6e-14`.
  *Correction recorded:* an initial control applied **arbitrary** simple-root
  permutations and appeared to fail for `N >= 4`. An arbitrary permutation is not
  a Dynkin-diagram automorphism of `A_r` for `r >= 3` — it does not preserve the
  Cartan matrix — so that was a defect in the control, not in the kernel. The
  control now uses the actual automorphism group and passes.

## ML1B — The quotient collapses: stop condition fired

`K_Q(a,b) = 1/(|a||b|) sum_{lambda in a, mu in b} K_primary(lambda,mu)`, over the
frozen simple-current orbits. The fusion tensor is not used anywhere in this
construction.

Because `K_primary` is **bilinear** in the charges, the exact orbit average is the
Gram of the **orbit-mean charges** (verified elementwise, `<1e-12`). The simple
current acts on the weight lattice as an order-`n` outer automorphism whose orbit
average projects onto its invariant subspace — the *same* vector for every orbit,
**including fixed-point orbits of different size**:

| SU(2)_6 orbit | size | mean charge | | SU(6)_2 orbit | size | mean charge |
|---|---|---|---|---|---|---|
| `[0,6]` | 2 | `-0.75` | | `[0,3,8,14,18,20]` | 6 | `[0.0283, 0.0680, 0.1443, 0.3536, 1.4717]` |
| `[1,5]` | 2 | `-0.75` | | `[1,5,11,16,19,9]` | 6 | *identical* |
| `[2,4]` | 2 | `-0.75` | | `[2,7,13,17,6,12]` | 6 | *identical* |
| `[3]` | **1** | `-0.75` | | `[4,10,15]` | **3** | *identical* |

Consequently **every** orbit kernel, in all ten theories, is an exactly constant
rank-one matrix, and its RKHS is `span{1}`.

### Dual-pair comparison on the identical canonical semantic domain

Target-side labels pulled back through the frozen concrete `Theta` (AG5's bridge,
not re-identified here):

| pair | trace L | trace R | scale `c` | shape deviation | `K_L = c * Theta*K_R` residual |
|---|---|---|---|---|---|
| SU(2)_3 ↔ SU(3)_2 | 0.450 | 0.830 | 0.5424 | `1.1e-16` | `5.6e-17` |
| SU(2)_4 ↔ SU(4)_2 | 1.000 | 2.625 | 0.3810 | `5.6e-17` | `5.6e-17` |
| SU(2)_5 ↔ SU(5)_2 | 1.339 | 4.526 | 0.2959 | `5.6e-17` | `1.1e-16` |
| SU(3)_4 ↔ SU(4)_3 | 5.926 | 8.438 | 0.7023 | `5.6e-17` | `2.2e-16` |
| SU(2)_6 ↔ SU(6)_2 | 2.250 | 9.269 | 0.2428 | `1.1e-16` | `1.1e-16` |

The two sides are **exact scalar multiples of one another**. The trace-normalised
shapes are identical to machine precision.

### The residual difference is pure scale, not geometry

A fixed ridge parameter makes the scalar `c` *look* like a difference. It is not.
With `K_3 = K_Q ⊗ K_Q ⊗ K_Q` and the target `f = M(a,b,c)` (identical on both
sides after `Theta`, deviation `0.0`), rescaling the ridge parameter by `c^3`
makes the predictors agree along the entire frozen regularization path:

| pair | `c^3` | `max abs(pred_L(lam) - pred_R(lam/c^3))` |
|---|---|---|
| SU(2)_3 ↔ SU(3)_2 | 0.1596 | `1.8e-12` |
| SU(2)_4 ↔ SU(4)_2 | 0.0553 | `6.0e-11` |
| SU(2)_5 ↔ SU(5)_2 | 0.0259 | `4.4e-11` |
| SU(3)_4 ↔ SU(4)_3 | 0.3464 | `1.2e-08` |
| SU(2)_6 ↔ SU(6)_2 | 0.0143 | `5.2e-10` |

So the dual sides trace the *same* learning curve, merely reparameterised in the
regularization constant. There is no architecture-dependent learning geometry
left to measure.

For completeness, the task is in any case unlearnable in this RKHS: `K_3` has
rank 1 out of `Q^3`, the target projection residual is `0.612` and the
kernel–target alignment `0.625` — **bit-identical on both dual sides**.

## Verdicts

**`DUAL_LEARNING_GEOMETRY_NULL`** — semantically identical dual presentations show
no reproducible architecture-dependent learning complexity under the
architecture-induced primary kernel. The difference is exactly one scalar,
absorbed by the regularization path.

**`LOCAL_EXCURSION_ASSOCIATION_NULL`** — reported for completeness, but this
verdict is **undefined rather than measured**: `Delta_learn` is identically zero
up to the scale reparameterization, so there is no quantity to associate with
`E_LR`. It should **not** be read as evidence against an association.

## What this does and does not show

* It does **not** overturn the AG0–AG5 geometry. Local screening distance is still
  nonzero on dual edges, and semantic distance is still exactly zero there.
* It shows that **this particular** architecture-induced observable — the exact
  bilinear Gram of bosonic primary charges — carries no information that survives
  the simple-current quotient. The collapse is structural, not numerical, and is
  a property of orbit averaging a bilinear form, not of the dual pairs.
* The obstruction is specific and diagnosable: **any kernel that is bilinear (or
  more generally affine) in the primary charges will collapse the same way**,
  because orbit averaging commutes with the bilinear form and lands on the
  invariant subspace of the simple current. Escaping it requires an observable
  that is genuinely nonlinear in the charge *before* quotienting — which is
  exactly what this campaign forbids adding by hand.

## Artifacts

`ml0_current_certification.json`, `primary_kernels.csv`,
`orbit_kernel_collapse.json`, `SUMMARY.json`, `kernel_quotient_collapse.png`.

Runner: `scripts/run_architecture_geometry_ml1.py`.

## Stop

ML1 stops here. ML1C–ML1H were not run, no hand-designed nonlinear kernel was
substituted, and ML2 is not launched.
