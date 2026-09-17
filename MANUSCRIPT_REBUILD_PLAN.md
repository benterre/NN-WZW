# Manuscript rebuild plan

17 September 2026.  Baseline `84a719f` (merge of `ddc4906`, `895739e`, `10b5034`).
**The manuscript is not edited by this document.**  This is the mapping from the
existing reports to the new scientific order, to be executed only after the
wordings in [`FINAL_CLAIM_LEDGER.md`](FINAL_CLAIM_LEDGER.md) are agreed.

## Why the order changes

The old reports grew by accretion around the learning claims, which are now the
weakest results in the set.  The evidence actually forms one line: an obstruction
(I), a construction that evades it (II–III), a no-go that forces the right object
(IV), the object itself (V–VI), an independent realization comparison (VII), and
then what finite resources can and cannot do with it (VIII–X).  The learning
results belong last and are stated negatively.

Existing sources, by short name used below:

| short name | file |
|---|---|
| P1 | `level-rank-metric/PHASE1_REPORT.md` |
| P2a | `level-rank-metric/PHASE2a_1_3.md` |
| AGML | `level-rank-metric/Level-Rank Architecture Geometry and ML Diagnostics.md` |
| AG6 | `level-rank-metric/ag6_review/REPORT.md` |
| P2b | `level-rank-metric/phase2b/REPORT.md` |
| P2c | `level-rank-metric/phase2c/REPORT.md` |
| ST | `level-rank-metric/same_theory/REPORT.md` (collaborator, immutable) |

---

## I. Classical commuting-bilinear obstruction

* **Survives**: the sign-theorem derivation and its negative regression test.
* **Delete**: any surviving framing of the commuting positive-stochastic current
  as a candidate realization rather than a falsified one.
* **Restrict**: the no-go to the declared commuting bilinear class, in the
  theorem statement itself and not in a footnote.
* **Insert**: nothing new; promote the existing result to Section I.
* **Retain**: the sign table (`sigma_k/sigma_f^2 = -1` against `+1`).
* **Retire**: nothing.
* **Evidence**: `df16e07`; `nnwzw/positivity/`; claim **D1**.

## II. CAR/free-fermion positive-level reconstruction

* **Survives**: the Schwinger-term derivation; the exact mode algebra.
* **Delete**: nothing.
* **Restrict**: "unique realization" phrasing if present anywhere — the claim is
  existence with certified sign and level, not uniqueness.
* **Insert**: an explicit display of the single Wick sign that separates II from
  I.  It is the hinge of the paper and is currently buried in a module docstring.
* **Retain**: the affine-relation residual table (`0.0e+00`, level read off the sea).
* **Retire**: nothing.
* **Evidence**: `188cad6`, re-verified at `ddc4906`; `nnwzw/operator/car.py`; **D2**.

## III. Common level-rank Fock embedding and stress decomposition

* **Survives**: P1 §1 metric catalogue (heavily cut); the `NK = 6` embedding; the
  branching `Lambda^2(C^2 (x) C^3) = (3,3bar) + (1,6)`; stress decomposition.
* **Delete**: P1 §6 "Recommended course of action after Phase 1" — superseded by
  what was actually done.
* **Restrict**: P1 §2 ("what is the comparison actually claiming") — fold its
  honest scope sentences into the section rather than keeping it as a standalone
  apologia.
* **Insert**: the `KZ_SCALE = 2` convention, fixed once here with its
  justification, so V and VI can use it without re-deriving.
* **Retain**: the branching table and dimension count `9 + 6 = 15`.
* **Retire**: P1 §1 tables that catalogue metrics never used downstream.
* **Evidence**: `06aacac`, `188cad6`.

## IV. Finite local-wedge no-go

* **Survives**: the statement of the charged-readout problem.
* **Delete**: the Phase 2d narrative verdict `CHARGED_BACKGROUND_AMBIGUOUS` as a
  *result* — it is superseded.  Keep one paragraph recording that the route was
  tried, otherwise Section IV is unmotivated.
* **Restrict**: the no-go to the declared local `(1,1,2,2)` wedge ansatz with an
  invariant charge-six background in a finite one-particle space.
* **Insert**: the skew-Howe theorem
  `[Lambda^6(H_L (x) C^6)]^{SU(6)} = Sym^6 H_L (x) det`, replacing the weaker
  Schur-lemma subspace argument, plus the rank-one verification of the amplitude
  matrix.
* **Retain**: the invariant-dimension table for `L = 1..4`.
* **Retire**: the Phase 2d measurement table of equal channel ratios — the
  theorem subsumes it.
* **Insert (mandatory closing sentence)**: what the theorem does *not* exclude,
  because Section V does exactly that.
* **Evidence**: `ddc4906`; `level-rank-metric/phase2e_affine_sewing/LOCAL_WEDGE_NO_GO.md`; **D3**.

## V. Affine modules and conformal-block sewing

* **Survives**: nothing from the old reports; this is new.
* **Delete**: P2a §"What Test Two should now explain" and §"One extra diagnostic"
  — both are planning text overtaken by results.
* **Restrict**: convergence claims to the tested descendant cutoffs; the series
  has radius 1 and degrades toward `x = 1`.
* **Insert**: modules, Shapovalov form, integrability null reduction, Ward
  couplings, `L_0` propagation; the two checks that carry the most weight — Gram
  kernel equals the singular submodule at every grade, and the Shapovalov form
  equals the CAR/Fock inner product to `0.0e+00`.  The `2/5` must be shown
  emerging **before** any comparison with a KZ solution.
* **Retain**: nothing old.
* **Retire**: nothing old.
* **Evidence**: `ddc4906`; `phase2e_affine_sewing/AFFINE_SEWING_STATUS.md`; **D4**.

## VI. Exact level-rank block pairing and monodromy

* **Survives**: the Test One pairing derivation (`06aacac`) and its horizontality
  equations.
* **Delete**: nothing.
* **Restrict**: to the `SU(2)_3 ↔ SU(3)_2` pair at the frozen externals; `P` is a
  bilinear pairing, not a linear map, and the old wording that suggests otherwise
  must go.
* **Insert**: survival of the frozen pairing under the independently sewn blocks
  without refitting; the order-by-order constancy of the pairing invariant; the
  analytic monodromy identity and the resolution of the `3.742e-04` residual as a
  chord-versus-arc discretisation artifact.
* **Retain**: the frozen pairing matrix and the exponent-cancellation table.
* **Retire**: any presentation of `3.742e-04` as an unexplained residual.
* **Evidence**: `ddc4906`; `phase2e_affine_sewing/level_rank_sewing.json`; **D5**.

## VII. Same-theory realization comparison

* **Survives**: ST §§1–7 essentially in full; this is the collaborator's result
  and is cited, not rewritten.
* **Delete**: nothing.
* **Restrict**: carry ST's own scope sentences verbatim — tested current-sector
  observable quotient only, one declared CPU task, and the unreduced auxiliary
  polynomial difference that must not be called identically zero in Fock space.
* **Insert**: a pointer to `SAME_THEORY_FINAL_INTERPRETATION.md` and to the fact
  that the affine-sewing dependency ST lists as unavailable has since been
  supplied (`COLLABORATOR_AFFINE_SEWING_HANDOFF.md`).
* **Retain**: ST figures `physical_distance`, `response_and_learning`.
* **Retire**: nothing of ST's.
* **Evidence**: `10b5034`; **D7**.

## VIII. Finite-resource compression and Hardy grading-shell geometry

* **Survives**: P2c §2 (O9 fits an adapted subspace, with its optimizer
  qualification) as background only.
* **Delete**: P2b §8 "Consequences for architecture and cost claims" — the cost
  consequences drawn there are not supported by complete accounting.
* **Restrict**: P2b §3/§4 oracle-saturation claims to the metrics and ranks they
  were measured on.
* **Insert**: compression by second quantisation; the exact-CAR / destroyed-affine
  split (both residuals `1`) and the verbatim sentence "finite projectors define
  reduced-order approximations to observables of the exact affine CAR/Fock
  theory; they are not finite exact WZW realizations"; then the Hardy analysis —
  `U(1)_h` grading invariance, the complete-shell stationarity theorem, strict
  local minima with complete shells, saddles with a partial shell, and the honest
  statement that the partial-shell vanishing is measured but unexplained.
* **Retain**: the compression-definition table.
* **Retire**: any figure implying the compressed system is an exact WZW theory.
* **Evidence**: `895739e`, `ddc4906`; `PHASE2_FINAL_INTERPRETATION.md`,
  `hardy_criticality/HARDY_CRITICALITY.md`; **D8**, **D12**.

## IX. Adaptive-subspace result and negative neural result

* **Survives**: P2a §"Test Three result: an oracle representation advantage
  already exists" — but only as the *neutral*-task precursor, explicitly
  distinguished from the charged task.
* **Delete**: the 33–60% partial-cost material wherever it appears; any framing
  in which the network is the subject of the result rather than an object being
  tested.
* **Restrict**: `NEURAL_SUBSPACE_IMPROVES_FIXED_RANK` (Test Three) to the neutral
  task it was measured on; it does not transfer to the charged task.
* **Insert**: `eta_direct = 0.626, 0.942`; `eta_O9 = 0.436, 1.001`; the ~24x
  parameter count; O9 seed divergence against direct-Grassmann stability;
  geometry-assisted O9 not beneficial; functional equivalence from geometrically
  distinct projectors; `DUAL_TRAINING_DIFFERENT`; `COST_ADVANTAGE_NOT_ESTABLISHED`.
* **Retain**: the arm-comparison table.
* **Retire**: any cost figure not produced by the complete setup/query accounting.
* **Mandatory**: the `m = 16` oracle match is never restated as a neural advantage.
* **Evidence**: `895739e`; **D9**, **D10**.

## X. Finite-width stochastic limitations and open problems

* **Survives**: ST §6 (finite neural width, uncertainty, cost).
* **Delete**: nothing.
* **Restrict**: to the tested estimator, widths and ensemble counts.
* **Insert**: the declared open list — independent reproduction pending,
  finite-width sampling noisy, no universal cost theorem, partial-shell
  stationarity unexplained.  All four are future work, none is a prerequisite.
* **Retain**: the width-scaling table and the `1/w` bias derivation.
* **Retire**: nothing.
* **Evidence**: `10b5034`; **D11**.

---

## Auxiliary material, clearly separated

AGML (AG0–AG5, ML0/ML1, primary-level diagnostic) and AG6 are **not** part of
I–X.  They concern distances between architectures and semantic contraction, not
the WZW physics.

**AG6 must carry an explicit historical/auxiliary label.**  Its sampler is the
commuting positive-stochastic construction that Section I falsifies as a physical
WZW realization; AG6's own corrected verdict is
`FOURTH_ORDER_ADDS_NO_INFORMATION`, and its value to this manuscript is as a
negative control, not as physics.  It must never be read as a statement about the
chiral WZW probability law (see **D6** forbidden wording).

Proposal: one appendix, "Auxiliary architecture-geometry diagnostics", opening
with a sentence stating that nothing in Sections I–X depends on it.  Do not
interleave AG figures with the WZW sections.

## Figures to build

1. The `2/5` emerging: sewn channel ratio against `x` with the KZ prediction
   overlaid — the central claim of V.
2. KZ series residual against descendant cutoff, both sides — shows VI rests on a
   converged object.
3. Held-out error against rank for Hardy / random / direct / O9 / oracle, with the
   symmetric ranks visibly flat — carries VIII and IX together.
4. Curvature spectrum at the Hardy point, complete-shell against partial-shell
   rank — the minimum/saddle distinction.

## Order of work

1. Agree the ledger wordings, especially the forbidden column.
2. Draft V and VI first; they are the most finished and they fix notation.
3. Draft IV against V so the scope sentence is written once and reused.
4. Draft VIII, IX, X last — their wording is the most easily overstated.
5. Only then patch the old reports section by section against the ledger.
