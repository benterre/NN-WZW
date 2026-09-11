# Architecture Geometry v1 — Specification (AG0–AG3)

**Question.** Can we define observable-space metrics that distinguish the local
Wakimoto/CK architectures engineering `SU(N)_K` and `SU(K)_N`?

**Scope of this pass.** AG0–AG2 in full, AG3 as a feasibility gate. No model is
trained, no composite one-number architecture metric is constructed, and **no
semantic-contraction claim is made**. The hypothesis under test is only that the
metrics expose *distinct layers* of architecture geometry. It is explicitly **not**
claimed that certified dual pairs should be locally closest.

Runner: `scripts/run_architecture_geometry_v1.py`.
Modules: `nnwzw/geometry/{architecture,current,screening,tangent,distances}.py`.

---

## AG0 — Frozen conventions

| Convention | Frozen value |
|---|---|
| Probe grid | `x_m = linspace(-1, 1, 16)` — **real**, deterministic, no sampling |
| Regulator | `epsilon = 0.3` |
| Regulated two-point | `H_eps(i,j) = 1 / ((x_i - x_j)^2 + epsilon^2)` |
| Generator normalisation | `tr(T^A T^B) = delta^{AB}/2`, i.e. `kappa = I/2` (certified `su_generators`) |
| Root normalisation | `(theta,theta) = 2`; for `A_{N-1}` every root has length² 2, so the simple-root Gram **is** the Cartan matrix |
| `h^vee` | derived from the root-sum identity `sum_{beta>0} beta_i beta_j = h^vee delta_ij`, **not** assumed equal to `N` |
| `lambda` grid | `logspace(-3, 2, 41)` |

### Why the grid must be real

On the complex unit circle `(z_i - z_j)^2` is complex, so `H_eps` is complex
*symmetric* rather than Hermitian and **is not a covariance at all**. Its hermitised
part carries negative eigenvalues (6 of 48 for SU(2)), which makes spectral entropy,
effective rank and Bures ill-defined and puts a **pole** in
`d_eff(lambda) = sum_i lam_i/(lam_i + lambda)` wherever the grid passes near
`-lam_min`: the observed value was `d_eff = 112.5` for a 48-dimensional operator at
`lambda = 1.334`, against `-lam_min = 1.384`.

On a real grid `H_eps = G . G` elementwise with `G_ij = 1/sqrt(d^2 + eps^2)` the
positive-definite inverse multiquadric, so `H_eps` is PSD by the Schur product
theorem (`min eig = 0.147`) and the current Gram is a genuine prior covariance:
`d_eff` is then positive, monotone in `lambda` and bounded by the matrix dimension.

The frozen capacity campaign uses the unit circle, but its claim is the algebraic
Kronecker factorisation certificate, which is an identity in the points and holds on
either grid. The AG track additionally needs positivity, so it fixes a real grid.
A regression test asserts PSD-ness and the `d_eff` bound.

Atlas (8 theories): SU(2)_3, SU(2)_4, SU(2)_5, SU(3)_2, SU(3)_4, SU(4)_2, SU(4)_3, SU(5)_2.
Certified level-rank edges: (2,3)↔(3,2), (2,4)↔(4,2), (2,5)↔(5,2), (3,4)↔(4,3).
**All 28 unordered pairs are computed**; nothing is restricted to the four dual edges.

Per-theory record: `N`, `K`, primitive budget `2NK`, current dimension `N^2-1`,
boson rank `N-1`, positive-root / betagamma count `N(N-1)/2`, integrable primary
count `C(N+K-1, K)`, simple-current orbit data (read from the frozen level-rank
backend, not assumed), `h^vee`, and the frozen grid/regulator/normalisation.

### Nuisance transforms (declared before measuring)
1. permutation of primitive channels;
2. permutation of current generators;
3. orthogonal/unitary basis change of the current generators, `(U (x) I) C (U (x) I)^dagger`;
4. permutation of simple roots;
5. global current normalisation (rescale by 3.7) **followed by explicit renormalisation**.

Declared invariants must be unchanged under 1–4, and unchanged under 5 after
renormalisation.

---

## AG1 — Exact current-prior geometry

With `kappa = I/2` exactly,

```
C_raw  = K * (kappa (x) H_eps) = (K/2) I_{N^2-1} (x) H_eps
C_norm = C_raw / K             = (1/2) I_{N^2-1} (x) H_eps
```

Both are cross-checked against the direct Wick-contracted covariance construction
and against the Kronecker certificate in `level_rank_capacity`.

Recorded per theory: matrix dimension, numerical rank, trace, Frobenius norm,
spectrum, spectral entropy, participation/effective rank `(Tr C)^2 / Tr(C^2)`, and
`d_eff(lambda) = Tr[C (C + lambda I)^{-1}]` on the frozen `lambda` grid.

### Intensive and extensive are reported separately — never as one scalar

* **Intensive** (shape only): every eigenvalue carries mass `1/n`, spectra rescaled
  to mean one. Total scale and eigenvalue count are normalised away.
* **Extensive** (multiplicity retained): the eigenvalue-counting-function distance
  `int |N_A(t) - N_B(t)| dt`, with every eigenvalue carrying unit mass. Well defined
  for unequal dimensions and grows with the multiplicity gap.

Both are computed from **exact step CDFs**, not from `np.quantile`. Quantile
matching interpolates between *order statistics*, so two samples describing the
identical measure with different multiplicities (48 = 3x16 eigenvalues versus
128 = 8x16) produce a spurious residual of order `1e-2` that does **not** vanish as
the quantile grid is refined. That artifact sits precisely on the claim AG1 has to
adjudicate, so the estimator is closed-form.

Additional pairwise quantities: rank difference, trace difference, and

* equal dimension → **canonical** Bures/Wasserstein
  `d^2 = tr A + tr B - 2 tr((A^{1/2} B A^{1/2})^{1/2})`;
* unequal dimension → normalised spectral distance + rank difference + trace
  difference, plus an **explicitly labelled optimal-zero-padding Bures value**
  carrying `bures_is_canonical = false` and a caveat string. Padding is never
  silently applied and never called canonical (5 of 28 pairs are equal-dimension
  and therefore canonical; 23 are not).

Effective-dimension distance, extensive and intensive:

```
D_eff^2      = int [ d_eff_A(lambda) - d_eff_B(lambda) ]^2  d log lambda
D_eff_int^2  = same, each curve divided by its current dimension N^2-1
```

### Prediction to be explicitly passed or falsified
> After `J -> J/sqrt(K)` the intensive current spectral shape is identical across
> theories for fixed `H_eps`, while the extensive multiplicity is proportional to
> `N^2 - 1`.

---

## AG2 — Convention-explicit bosonic screening geometry

The Cartan current implemented in `Wakimoto_claude.py` is

```
H^a = i sqrt(k + h^vee) sum_j (alpha^vee_a)_j dphi_j + sum_beta (beta, alpha^vee_a) g^b b_b
```

so the free boson is normalised as `i sqrt(k + h^vee) (alpha^vee . dphi)` and the
simple-screening charge Gram is

```
G_ab = (alpha_a, alpha_b) / (k + h^vee)
```

This proportionality is **verified from the implemented normalisation**, not
assumed: `h^vee` is read from the root-sum identity, and `G = A_{N-1}/(N+K)` is
checked elementwise, as is `h^vee = N`. The Cartan spectrum is cross-checked against
`lambda_j(A_r) = 2 - 2 cos(pi j / (r+1))`.

Recorded per theory: screening rank, Gram, spectrum, trace-normalised spectrum,
spectral entropy, effective rank, boson rank, betagamma/positive-root count, simple
screening count, denominator `N+K`; pairwise spectral Wasserstein distances,
intensive and extensive.

### Screening-incidence sub-diagnostic: `NOT_AVAILABLE`

No screening current is implemented anywhere in the code base — the string `screen`
does not occur in `Wakimoto_claude.py` or `Wakimoto.py`. The support/incidence of
simple screening currents on the betagamma fields therefore cannot be read off
without introducing new theory assumptions, so this sub-diagnostic is marked
**`NOT_AVAILABLE`** rather than invented.

What *is* implemented is the Cartan-current-to-root incidence
`bcoef = positive_roots . simple_coroots^T`. Its singular spectrum is reported
separately, **under its own name**, and is not passed off as the screening
incidence.

---

## AG3 — Prior tangent kernel (feasibility gate)

### What `xi` is in this code base
The current sector contains **no trainable parameters**. Currents are built from
free-field modes drawn from a fixed Gaussian measure. So `xi` is the *primitive
Gaussian coordinate*, and the object is the **PRIOR TANGENT KERNEL / Jacobian Gram**

```
Theta(x,x') = E_mu[ grad_xi O(x;xi) grad_xi O(x';xi)^dagger ]
```

It is **not** an NTK; calling it one would misdescribe the parameterisation. No
Neural Tangent Hierarchy term is implemented in this pass.

### Analytic result (derived before measuring)
The current is *bilinear* in the primitives. With `psi = L eta`, `L L^T = G`,
`G . G = H_eps` elementwise, and `J^A_m = sum_c conj(psi_{c,.,m})^T T^A psi_{c,.,m}`,
the holomorphic half of the Jacobian Gram is `K H_{mn} kappa^{AB} = C_raw`, and the
antiholomorphic half contributes an identical copy:

```
Theta = 2 * C_raw     (exactly)
```

The PTK is a scalar multiple of the prior covariance in this sector. Per the gate
instruction this is reported as a structural result and **nothing further is
added**.

Prototyped on SU(2)_3, SU(3)_2 (certified partners) and SU(2)_5 (non-dual control),
verified analytically and by Monte Carlo over 4 frozen seeds x 40000 samples.

---

## Gate semantics

| Gate | PASS condition |
|---|---|
| AG0 | definitions frozen and invariance conventions explicit |
| AG1 | exact and numerical agree, and the extensive/intensive distinction is demonstrated |
| AG2 | screening computed convention-explicitly and passing analytic + invariance checks |
| AG3 | outcome recorded — any of `PTK_ADDS_GEOMETRY`, `PTK_COLLAPSES_TO_PRIOR`, `PTK_NOT_WELL_DEFINED_FOR_CURRENT_PARAMETERIZATION`, `PTK_NUMERICALLY_UNRESOLVED` is legitimate |

## Controls

1. **primitive budget** — every certified level-rank pair has identical `2NK`.
2. **current normalisation** — the intensive spectral shape collapses as predicted.
3. **extensive current** — level-rank pairs with `N != K` retain rank/multiplicity separation.
4. **screening** — for `N != K` the dual partners share the denominator `N+K` but differ in screening rank and spectrum.
5. **basis invariance** — the five nuisance transforms leave declared invariants unchanged.
6. **exact vs numerical** — every closed-form expression agrees with its numerical construction.

## Outputs

`ARCHITECTURE_GEOMETRY_SPEC.md`, `theory_fingerprints.json`, `current_geometry.csv`,
`current_pairwise_distances.csv`, `screening_geometry.csv`,
`screening_pairwise_distances.csv`, `tangent_geometry.json`, `pairwise_atlas.csv`,
`SUMMARY.json`, and plots: `current_spectra_normalized.png`, `d_eff_extensive.png`,
`d_eff_intensive.png`, `screening_spectra.png`, `pairwise_distance_heatmaps.png`.

## Stop condition

This pass stops after AG3. It does not construct a composite one-number architecture
metric, train a model, use a higher NTK hierarchy, claim semantic contraction, alter
the certified level-rank bridge, or tune diagnostics to make dual pairs special.
