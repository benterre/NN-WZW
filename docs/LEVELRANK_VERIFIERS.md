# Level-Rank Verifiers

This is the pre-discovery level-rank verification engine: a compact,
reusable library for auditing candidate level-rank correspondences among the
classical Cartan series (currently C, odd B/B, and resolved B-even/D-odd)
against four independent evidence layers. It is deliberately prior to, and
does not depend on, the later architecture-duality / discovery-engine
campaign (see `docs/PRE_DISCOVERY_VERIFIER_INTEGRATION_AUDIT.md` for the
exclusion boundary).

## The evidence hierarchy

```
kinematic -> algebraic -> modular -> categorical  (-> optional bridge)
```

Passing an earlier gate is **never** treated as evidence for a later one.
Every gate returns its own `nnwzw.verifiers.result.VerifierResult`; a
composite `LevelRankVerification` collects all of them and exposes a
`gate_table()` so a caller can see exactly which layers passed, rather than
one collapsed boolean.

### Kinematic verifier

What it establishes: basic representation-size sanity for each side of a
candidate pair -- positive rank, positive integer level, positive dimension
and dual Coxeter number, a finite positive Sugawara central charge -- using
the collaborator's exact `Wakimoto_claude.SimpleLieAlgebra` (unmodified,
wrapped not reimplemented). For the C-type family it additionally checks the
central-charge sum rule `c(C_n,k) + c(C_k,n) = 2nk`, which the collaborator's
own `Wakimoto_claude.run_level_rank` duals table already certifies.

What it does **not** establish: agreement of central charges (or the C-type
sum rule) is never used as evidence that the algebraic, modular, or
categorical gates will pass. For the odd-B/B and resolved-B/D families, no
certified central-charge sum rule exists anywhere in the ported source
material -- those verifiers work entirely in representation-label/S-matrix
space -- so the kinematic gate reports both central charges as diagnostics
only and passes on basic arithmetic sanity, never on an assumed equality.

### Algebraic verifier

What it checks: exact, family-specific structural identities that are
logically prior to (and independent of) the fusion-ring comparison itself --
integrable-weight enumeration validity, simple-current involution
correctness, orbit/packet construction (bijectivity, vacuum preservation,
sector preservation), quantum-dimension scaling relations, and S-matrix
sector relations. Concretely:

- **odd B/B**: orbit-map bijectivity, vacuum/sector preservation, the
  fixed-point/length-two exchange rule, the spinor quantum-dimension scaling
  relation (Fuchs-Schweigert Eq. 3.29), and the tensor/spinor S-matrix sector
  relations (Eq. 3.30).
- **resolved B/D**: resolved-packet map bijectivity and vacuum preservation,
  the fixed<->spinor-symmetric resolution-multiplicity rule, the
  B/D S-matrix scaling relation, and the half-integer conformal-weight-sum
  quantization.
- **C-type**: has no separate algebraic layer distinct from the categorical
  fusion comparison in the ported source; its map/vacuum/bijectivity checks
  are reported as part of the categorical result (see below).

### Modular verifier

What it compares: for every backend (each side of every family), Kac-
Peterson determinant S-matrix unitarity, symmetry, self-conjugacy/charge-
conjugation (`S^2 = C`), Verlinde-formula integrality, non-negativity, the
fusion-ring vacuum identity `N_0 = 1`, and (where computed) full fusion-ring
associativity.

### Categorical verifier

How the level-rank correspondence itself is established: the exact fusion
tensor is computed via the Verlinde formula from the modular S-matrix, the
family-specific map is applied, and mapped fusion coefficients are compared
coefficient-by-coefficient. Every family's certified normalization ships
with its historically important correction preserved and tested:

- **C-type**: the raw subset-complement map does not send vacuum to vacuum;
  the certified map composes it with the order-two center simple current on
  the dual side (the "vacuum-normalized complement correction"). Both the
  raw-complement and a deterministic shuffled-map negative control are
  reported alongside the certified result.
- **odd B/B**: the certified orbit-fusion normalization is
  `total / sqrt(|A|*|B|*|C|)` -- each simple-current orbit is treated as an
  *orthonormal* basis vector, not merely an average. All four other
  candidate normalizations (`raw_sum`, `input_average`, `output_average`,
  `all_average`) are computed and reported as failing negative controls,
  along with a wrong-uniform-complement-map control.
- **resolved B/D**: the certified resolved invariant is asymmetric --
  `M_B(A,B;C) = (1/|A||B|) sum N^B` on the B (input-orbit-average) side,
  `M_D(P_A,P_B;P_C) = (1/(4|P_C|)) sum N^D` on the D (output-packet-average)
  side, `4 = |G_D|`. This is genuinely distinct from both the C-type
  correction and the odd-B/B orthonormal normalization -- do not conflate
  the three. Negative controls: unresolved single-orbit selection,
  same-input-average, orthonormal, raw, and a shuffled-packet map.

## Family-specific mappings: why C, odd B/B, and resolved B/D differ

The three families require genuinely different map implementations, not one
generic map instantiated three ways:

- **C** (`(C_n)_k <-> (C_k)_n`): a bijection on individual integrable
  weights via subset complement + simple-current twist. No orbits involved.
- **odd B/B** (`(B_n)_{2k+1} <-> (B_k)_{2n+1}`): a bijection on
  order-two simple-current *orbits*, with a **sector-dependent** subset map
  (tensor-sector subsets are reflected as `x -> L+1-x` on the complement;
  spinor-sector subsets are left as the raw complement) and an orthonormal
  orbit-fusion normalization to make that orbit-level comparison exact.
- **resolved B/D** (`(B_k)_{2n} <-> (D_n)_{2k+1}`): not a bijection on
  ordinary orbits at all -- a spinor-symmetric D orbit maps to a non-fixed B
  orbit, while a spinor-conjugate *pair* of D orbits maps to one fixed B
  orbit. The D side must be resolved into packets (unions of one or two
  simple-current orbits) before a bijection with B tensor orbits exists, and
  the two sides then use different (asymmetric) normalizations.

`nnwzw.verifiers.levelrank.verify_level_rank_pair` provides one common
execution/diagnostics/serialization/testing interface over all three, via
`correspondence="C" | "B_odd" | "BD_resolved"`, while keeping each family's
map implementation in its own module (`nnwzw/verifiers/mappings/{c_type,
b_odd,bd_resolved}.py`).

## The optional bridge layer

`nnwzw/verifiers/mappings/bd_neural_bridge.py` attaches typed Wakimoto
highest-weight vertex readouts (Cartan-current charge jets, conformal-weight
jets, positive-root regularity, D-spinor-node conjugation as an orthogonal
automorphism) to every label entering the resolved B/D fusion
correspondence. It is reported as `layer="bridge"` and is **never** required
for, or conflated with, the algebraic/modular/categorical proof --
`verify_level_rank_pair` only runs it when `"bridge"` is explicitly included
in `gates`, and a pass/fail flip there does not change `passed` for the
target-fusion certification. Its own claim boundary (reproduced verbatim
from the source): certifies highest-weight readouts only, not the full
matrix-valued current-primary OPE under lowering currents.

## Architecture First claim boundary

This verifier stack certifies exactly the stated, recomputed data for each
gate it runs. A pass at the kinematic layer is not evidence for the
algebraic layer; a pass at the algebraic layer is not evidence for the
modular layer; a pass at the modular layer is not evidence for the
categorical layer; and a pass at the optional bridge layer is not evidence
for (nor required by) the categorical layer. No result in this engine
infers a stronger theory equivalence from a weaker gate, and no missing
computational gate is filled in from field-theory lore (see the kinematic
discrepancy notes in `docs/PRE_DISCOVERY_VERIFIER_INTEGRATION_AUDIT.md` for
a concrete instance of this rule being applied).
