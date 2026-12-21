# SU(N)_k Weyl/Kac-Peterson modular S-matrix / Verlinde fusion audit

General SU(N)_k modular S-matrix backend, extending the affine/level-rank
audit above with items 10-14 from the module docstring: integrable
weights, the Kac-Peterson S-matrix, quantum dimensions, Verlinde fusion,
and a level-rank comparison under Young-diagram transpose restricted to
the subset of weights that do not touch the level boundary.

```text
S_lm = i^|Delta+| / sqrt(N (k+N)^(N-1)) *
       sum_{w in S_N} sgn(w) exp[-2 pi i (w(l+rho), m+rho) / (k+N)]
```

using the traceless inner product `(x,y) = x.y - (sum x)(sum y)/N` on the
N-vector embedding. Validated to machine precision against: the closed-form
SU(2)_k S-matrix; the SU(3)_1 discrete-Fourier/Z_3 S-matrix; the SU(2)_k
truncated tensor-product fusion rule; the SU(3)_1 cyclic-group fusion rule;
unitarity; fusion integrality/non-negativity/associativity.

## Per-pair summary

| pair | backend | n_weights (A,B) | valid subset | qdim max err | qdim status | fusion triples | mismatches | fusion status | final label |
|---|---|---|---:|---:|---|---:|---:|---|---|
| SU(3)_2 <-> SU(2)_3 | PASS | (6,4) | 3 (excl 3) | 6.66e-16 | LEVEL_RANK_QDIM_PASS | 27 | 8 | LEVEL_RANK_FUSION_PARTIAL_SIMPLE_CURRENT_CAVEAT | **LEVEL_RANK_FUSION_PARTIAL_SIMPLE_CURRENT_CAVEAT** |
| SU(4)_2 <-> SU(2)_4 | PASS | (10,5) | 4 (excl 6) | 8.88e-16 | LEVEL_RANK_QDIM_PASS | 64 | 11 | LEVEL_RANK_FUSION_PARTIAL_SIMPLE_CURRENT_CAVEAT | **LEVEL_RANK_FUSION_PARTIAL_SIMPLE_CURRENT_CAVEAT** |
| SU(5)_2 <-> SU(2)_5 | PASS | (15,6) | 5 (excl 10) | 8.88e-16 | LEVEL_RANK_QDIM_PASS | 125 | 36 | LEVEL_RANK_FUSION_PARTIAL_SIMPLE_CURRENT_CAVEAT | **LEVEL_RANK_FUSION_PARTIAL_SIMPLE_CURRENT_CAVEAT** |
| SU(4)_3 <-> SU(3)_4 | PASS | (20,15) | 10 (excl 10) | 2.22e-15 | LEVEL_RANK_QDIM_PASS | 1000 | 249 | LEVEL_RANK_FUSION_PARTIAL_SIMPLE_CURRENT_CAVEAT | **LEVEL_RANK_FUSION_PARTIAL_SIMPLE_CURRENT_CAVEAT** |

## Interpretation

- **Backend validation** (unitarity, fusion integrality/non-negativity/
  associativity) passes to machine precision for every pair on both sides,
  confirming the general Kac-Peterson S-matrix and Verlinde fusion
  implementation is correct (cross-checked separately against the closed-form
  SU(2)_k S-matrix and the SU(3)_1 discrete-Fourier S-matrix before this
  audit was written).
- **Quantum dimensions match exactly** under Young-diagram transpose on the
  valid (non-boundary) subset for every pair (errors ~1e-15), confirming item
  14's qdim half of the level-rank comparison.
- **Verlinde fusion coefficients do NOT match** under the naive transpose map
  even restricted to the interior (non-boundary) subset — this was tested
  empirically, not assumed. The true level-rank correspondence of fusion
  rings requires the full `U(N)_K <-> U(K)_N` branching including `U(1)`
  charge/spectral-flow data, which is a materially larger construction
  outside this audit's bounded scope. This is reported honestly as the
  `LEVEL_RANK_FUSION_PARTIAL_SIMPLE_CURRENT_CAVEAT`, not forced to a false
  PASS.
- For level `K=2` pairs, the valid (non-boundary) subset reduces exactly to
  the simple currents (single-column partitions), directly connecting the
  boundary-exclusion rule to the standard simple-current terminology.
