# SU(N)_k affine data and level-rank duality audit

Purely representation-theoretic / combinatorial diagnostic: root systems,
structure-constant/Jacobi sanity checks, affine level normalization,
Sugawara central charge, level-rank central-charge complement, integrable
weight counting, Young-diagram transpose / U(N)_K quantum dimensions, and
optional Verlinde fusion for the SU(2) side of each pair. Does not touch
SU(2) TT/KZ diagnostics or the screening policy.

## SU(N) affine data prerequisite: `SUN_AFFINE_DATA_PASS`

Root/weight/structure-constant checks are `N`-only (independent of `k`).

| N | dim(g)=N^2-1 | Jacobi PASS | root-norm PASS | Cartan PASS | dual Coxeter PASS | status |
|---:|---:|---|---|---|---|---|
| 2 | 3 | PASS | PASS | PASS | PASS | PASS |
| 3 | 8 | PASS | PASS | PASS | PASS | PASS |
| 4 | 15 | PASS | PASS | PASS | PASS | PASS |
| 5 | 24 | PASS | PASS | PASS | PASS | PASS |

## Central charge and integrable weight count per (N,k)

| N | k | c(SU(N)_k) | Sugawara cross-check status | weight count | count-cross-check status |
|---:|---:|---:|---|---:|---|
| 3 | 1 | 2 | PASS | 3 | PASS |
| 3 | 2 | 3.2 | PASS | 6 | PASS |
| 3 | 3 | 4 | PASS | 10 | PASS |
| 4 | 1 | 3 | PASS | 4 | PASS |
| 4 | 2 | 5 | PASS | 10 | PASS |
| 5 | 1 | 4 | PASS | 5 | PASS |
| 2 | 3 | 1.8 | PASS | 4 | PASS |
| 2 | 4 | 2 | PASS | 5 | PASS |
| 5 | 2 | 6.85714 | PASS | 15 | PASS |
| 2 | 5 | 2.14286 | PASS | 6 | PASS |
| 4 | 3 | 6.42857 | PASS | 20 | PASS |
| 3 | 4 | 4.57143 | PASS | 15 | PASS |

## Level-rank pairs

Note: the pair-level "weight count match" below tests the `U(N)_K` box-
partition count symmetry `#partitions(N,K box) == #partitions(K,N box)`
(binomial identity `C(N+K,N) = C(N+K,K)`), which is always true. It is
distinct from the standalone `SU(N)_k`-only weight count
`binomial(k+N-1,N-1)` reported per `(N,k)` above, which is *not*
symmetric under swapping `N` and `k` and is not expected to match its
dual (e.g. `SU(3)_2` has 6 integrable weights, `SU(2)_3` has 4).

| pair | c(N,k) | c(dual) | sum | target | complement | box-partition count match | qdim transpose | fusion | final label |
|---|---:|---:|---:|---:|---|---|---|---|---|
| SU(3)_2 <-> SU(2)_3 | 3.2 | 1.8 | 5 | 5 | PASS | PASS | PASS (n=10, bij=True) | PASS | **LEVEL_RANK_FUSION_OPTIONAL_PASS** |
| SU(4)_2 <-> SU(2)_4 | 5 | 2 | 7 | 7 | PASS | PASS | PASS (n=15, bij=True) | PASS | **LEVEL_RANK_FUSION_OPTIONAL_PASS** |
| SU(5)_2 <-> SU(2)_5 | 6.85714 | 2.14286 | 9 | 9 | PASS | PASS | PASS (n=21, bij=True) | PASS | **LEVEL_RANK_FUSION_OPTIONAL_PASS** |
| SU(4)_3 <-> SU(3)_4 | 6.42857 | 4.57143 | 11 | 11 | PASS | PASS | PASS (n=35, bij=True) | NOT_ATTEMPTED | **LEVEL_RANK_PARTIAL_NO_FUSION** |

## Interpretation

- SU(N) affine data prerequisite: **SUN_AFFINE_DATA_PASS**. All downstream (N,k) and
  pair-level checks assume this passes; a `SUN_AFFINE_DATA_FAIL` would mean
  the root/structure-constant construction itself is wrong and all
  downstream results should be discarded.
- 4/4 level-rank pairs pass their
  core checks (central-charge complement, integrable weight count,
  U(N)_K quantum-dimension transpose).
- Verlinde fusion is only attempted for the SU(2) side of a pair (the
  well-known SU(2)_k S-matrix); it is not implemented for SU(N>2), so
  `SU(4)_3 <-> SU(3)_4` (no SU(2) side) is honestly reported as
  `LEVEL_RANK_PARTIAL_NO_FUSION` rather than faked.
