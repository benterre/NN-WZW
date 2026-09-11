# AG4 — Semantic Geometry and Local-to-Semantic Contraction

**Question.** Do certified level-rank partners that are locally distinct in
Wakimoto/screening geometry become unusually close when compared through an
independently defined semantic/modular geometry?

**Verdicts (independent by construction, and they do not agree):**

| Gate | Verdict |
|---|---|
| AG4A semantic geometry | **PASS** — all exactness and invariance checks hold |
| Bridge held-out | **`SEMANTIC_BRIDGE_HELDOUT_PASS`** |
| Duality contraction | **`DUALITY_CONTRACTION_MIXED`** |

No model was trained. AG0–AG3 artifacts are untouched; AG4 writes only inside
`ag4/`.

---

## AG4A.1 — Semantic objects

Primary metric: the modular probability `p_a(b) = |S_ab|^2`. The **fusion tensor
is deliberately excluded** as a primary semantic metric — it was already consumed
in certifying the level-rank bridge, so it cannot serve as a held-out observable.
A structural test asserts the semantic metric never reads `theory.fusion`.

Verified for all eight theories: `p_a(b) >= 0`, every row sums to 1 (max
deviation `2.2e-16`), `S` unitary and symmetric, and `|S_ab|^2` invariant under
allowed row/column phase changes `S -> D_r S D_c` (max deviation `0` over 5 seeds,
while `S` itself demonstrably changes).

Quantum dimensions `d_a = S_0a / S_00` are computed in the repository's existing
convention and agree with the backend's stored `qdim` to `<1e-9`. They are kept
as a **separate diagnostic** and never mixed into the modular-probability results.

## AG4A.2 — Quotient to semantic sectors

`p_q(q') = (1/|q|) sum_{a in q} sum_{b in q'} |S_ab|^2`, over the frozen
simple-current orbits. The `1/|q|` average is over the **source** orbit only, so
each row is a probability distribution regardless of orbit sizes.

Orbit sizes are never assumed equal. The two fixed-point cases are handled
exactly: SU(2)_4 has sizes `[2,2,1]` and SU(4)_2 has `[4,4,2]` — these are the
certified (2,4)↔(4,2) edge, and the simple-current action is not free there.
The semantic measure weights an orbit by its true size, `mu_q = |q| / sum |q|`,
which is non-uniform exactly in those two theories; the uniform measure is
recorded alongside as a secondary convention.

Intrinsic sector distance: `d_sem(q,r) = H(p_q, p_r)` (Hellinger). Orbit
quantum-dimension features are recorded separately.

## AG4A.3 — Bridge-held-out validation

Θ is read from the frozen backend, where it is derived from **transpose
canonicalisation of the weights** — no modular data enters its construction, and
it is not re-identified here. A test asserts both the provenance and that
`bridge_heldout` contains no optimisation over Θ. Fusion-tensor equality is not
counted as a held-out validation.

Search is **exhaustive over all Q! permutations** (Q ≤ 5, so ≤ 120). Scrambles are
the non-automorphism permutations, where automorphisms are those leaving the
target's own modular-probability matrix invariant.

**Θ is rank 1 of all permutations on every held-out diagnostic for all four
certified edges**, with discrepancies at machine zero (≤ `3.3e-16`). For
SU(3)_4 ↔ SU(4)_3 the certified Θ is the *non-identity* `[0,1,3,2,4]` and is still
rank 1 of 120.

Two honest qualifications, recorded rather than glossed:
* **Vacuous scramble control at Q = 2.** For SU(2)_3 ↔ SU(3)_2 the target's
  semantic geometry is fully symmetric, so *every* permutation is an
  automorphism and no scramble exists. Θ is optimal, but that edge supplies no
  scramble evidence.
* **Observable degeneracy.** Some scrambles *tie* Θ: SU(4)_2 has two orbits of
  equal quantum-dimension share, so the qdim feature alone cannot separate them.
  A tie is a degeneracy of the observable, not a failure of the bridge; ties and
  strict losses are counted separately. No scramble ever beat Θ.

## AG4A.4 — Bridge-free semantic distance, all 28 pairs

Gromov–Wasserstein between `(d_intrinsic, mu)` spaces, **exact**, with no padding:

* equal cardinality and equal marginals → exhaustive permutation enumeration;
* otherwise → exhaustive enumeration of the transport-polytope vertices via
  spanning trees of `K_{Qa,Qb}` (Scoins' count `Qa^(Qb-1) Qb^(Qa-1)`; at most 2025
  here, verified by test).

The GW objective is indefinite, so a vertex optimum is not a proof of global
optimality. A Frank–Wolfe refinement from five starts was run on every pair:
**no interior coupling ever beat the vertex optimum** (`interior_beat_vertex`
false for all 28). Distances are invariant under independent relabelling of
semantic sectors (tested).

**All four certified edges have `D_sem = 0` exactly** (≤ `1.4e-16`): their semantic
metric-measure spaces are isometric. The smallest control distance is `0.172`.
This is a verification of level-rank duality of the modular data, not a discovery.

## AG4B.1 — Screening scale/shape split

The frozen AG2 data is unchanged; `G_scr = A_(N-1)/(N+K)` is split into

* `SCREENING_SHAPE` — trace-normalised spectrum (Cartan/rank geometry);
* `SCREENING_SCALE` — overall trace;
* `SCREENING_FULL` — the existing convention-explicit raw spectral distance.

These are reported separately and **never** combined into a weighted composite.

Verified exactly: at fixed N the shape spectrum is K-independent (max deviation
`1.1e-16`) and `trace x (N+K)` is constant across K (N=2: `2.0`; N=3: `4.0`;
N=4: `6.0`). So **K enters the simple-screening Gram only through the overall
scale**, as claimed.

## AG4B.2 — Scale-free contraction statistic

Raw `D_sem / D_local` is not used: the two distances have unrelated
normalisation. Instead, percentile ranks within the 28-edge atlas (0 = closest,
1 = farthest) give `C_rank = R_local - R_sem`; positive means far locally, close
semantically.

### C_rank of the four certified edges

| Edge | screening FULL | screening SHAPE | R_local (full) | R_sem |
|---|---|---|---|---|
| SU(2)_5 \| SU(5)_2 | **+0.815** | +0.889 | 0.889 | 0.074 |
| SU(2)_4 \| SU(4)_2 | **+0.630** | +0.685 | 0.741 | 0.111 |
| SU(2)_3 \| SU(3)_2 | **+0.333** | +0.500 | 0.333 | 0.000 |
| SU(3)_4 \| SU(4)_3 | **+0.333** | +0.333 | 0.370 | 0.037 |

All four are positive on both the full and the shape metric. Scale-only results
are kept separate.

**Ceiling effect, stated explicitly:** SU(2)_3|SU(3)_2 and SU(3)_4|SU(4)_3 are
already among the locally *closest* pairs (`R_local` 0.333 and 0.370), so there is
little room for a positive rank shift; their modest `C_rank` is bounded by the
statistic, not by the physics.

## AG4B.3 — Controls

1. **BRIDGE SCRAMBLE — PASS.** No scramble beat Θ on any diagnostic for any edge.
2. **PAIR-LABEL PERMUTATION — exact.** All `C(28,4) = 20475` four-edge subsets
   enumerated. Observed mean `C_rank` (full) `0.5278`; **51 of 20475** subsets are
   at least as extreme (percentile `0.9975`). Shape: `0.6019`, **22 of 20475**
   (percentile `0.9989`). The certified set is not the maximum. This is
   descriptive only — the 28 edges share theories, so these are not independent
   draws and **no iid p-value is claimed**.
3. **RANK-DIFFERENCE MATCH — separated.** At |Δ screening rank| = 1, 2 and 3 the
   dual mean exceeds every control in the stratum. (|Δ| = 0 contains no dual edge
   and is therefore uninformative.)
4. **N+K MATCH — NOT separated.** Eight pairs have equal `N+K` (4 dual, 4
   control). Dual mean `C_rank` `0.528` vs control mean `0.278`, but the control
   maximum `0.463` (SU(3)_4|SU(5)_2) exceeds the dual minimum `0.333`. **This is
   the single failing informative stratum and the reason the contraction verdict
   is MIXED rather than PRESENT.**
5. **ORBIT-COUNT MATCH — separated where testable.** The Q=3 block (6 pairs, 2
   dual, 4 control) separates cleanly: dual mean `0.722` against control max
   `0.111`. Q=2 and Q=5 each contain exactly one pair, which is the dual edge, so
   they supply no control and are uninformative.
6. **PRIMITIVE-BUDGET CONFOUND.** Within this eight-theory atlas the equal-`2NK`
   pairs are **exactly** the four certified level-rank pairs (verified by test).
   Therefore **AG4 cannot by itself disentangle duality from this structural
   selection property.** Any apparent duality effect here is confounded with
   equal primitive budget.

Only strata containing both a certified edge and a control count toward the
verdict; 5 informative strata were tested and 1 failed.

## AG4B.4 — Verdicts

**`SEMANTIC_BRIDGE_HELDOUT_PASS`** — the certified Θ predicts held-out modular
semantic geometry exactly and is never beaten by a scramble.

**`DUALITY_CONTRACTION_MIXED`** — all four certified edges show a positive
far-local/close-semantic rank shift, and the shift survives the rank-difference
and orbit-count matched controls, but it does **not** survive the `N+K`-matched
control. Combined with the primitive-budget confound, the certified edges are
suggestive but not established as exceptional among all architecture pairs.

The two verdicts are not forced to agree, and here they do not: the bridge
validates on semantic observables while the dual edges are not unambiguously
exceptional. That is a legitimate outcome.

## Artifacts

`semantic_geometry.json`, `semantic_pairwise_distances.csv`,
`bridge_heldout_validation.csv`, `screening_scale_shape.csv`,
`contraction_atlas.csv`, `matched_controls.json`, `SUMMARY.json`, and plots
`local_vs_semantic_heatmaps.png`, `rank_scatter_local_vs_semantic.png`,
`c_rank_all_edges.png`, `bridge_permutation_ranks.png`.

Runner: `scripts/run_architecture_geometry_ag4.py`.

## Stop condition

AG4 stops here. AG5 is not launched.
