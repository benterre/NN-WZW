# Test Three — status

| verdict | |
|---|---|
| neural subspace | **`NEURAL_SUBSPACE_IMPROVES_FIXED_RANK`** |
| dual presentations | **`RESOURCE_COMPARISON_UNRESOLVED`** |

Reported independently; contradictory metrics are not aggregated.

## Fixed-rank frontier (SU(2)_3 side, relative block error)

| rank `m` | A fixed Hardy | B learned CAR | ops | trainable params (B) |
|---|---|---|---|---|
| 2 | 8.2e-02 | 3.6e-02 | 8 | 1640 |
| 4 | 1.5e-02 | **1.8e-08** | 16 | 2864 |
| 6 | 3.1e-03 | 1.8e-08 | 24 | 3816 |
| 8 | 6.6e-04 | 1.8e-08 | 32 | 4496 |
| 12 | 3.4e-05 | 1.8e-08 | 48 | 5040 |
| 16 | 1.8e-06 | 1.8e-08 | 64 | 4496 |

The learned error **saturates at `1.8e-08` from `m = 4`**: the target block curve
has effective rank 4 in the ambient one-particle space, and the canonical Hardy
truncation simply is not aligned with it.

**Important scope limit.** Model B is the Eckart–Young *optimum over the rank-`m`
subspaces reachable by the O9 family*, i.e. the achievable bound, **not** the
output of running an optimizer. It says the trainable family *can* reach this; it
does not claim any particular training procedure does.

## Fixed-accuracy cost

| `eps` | side | ops fixed | ops learned | reduction | meaningful (>=20%) |
|---|---|---|---|---|---|
| 1e-2 | SU(2)_3 | 24 | 16 | 33.3% | yes |
| 3e-3 | SU(2)_3 | 32 | 16 | 50.0% | yes |
| 1e-3 | SU(2)_3 | 32 | 16 | 50.0% | yes |
| 1e-3 | SU(3)_2 | 40 | 16 | 60.0% | yes |

These are exact operation-count identities with no sampling uncertainty, so the
20% criterion is applied to them directly; no headline timing advantage is
claimed, since wall-time differences here are dominated by fixed overhead.

## Dual-presentation costs

| `eps` | model | rank SU(2)_3 | rank SU(3)_2 | ratio | transport overhead (ops) |
|---|---|---|---|---|---|
| 1e-2 | fixed | 6 | 6 | 1.00 | 1288 |
| 3e-3 | fixed | 8 | 8 | 1.00 | 1288 |
| 1e-3 | fixed | 8 | 10 | 0.80 | 1288 |
| all | learned | 4 | 4 | 1.00 | 1288 |

Five of six threshold/model cells are **exactly equivalent**; one cell (`1e-3`,
fixed Hardy) has SU(2)_3 cheaper. A single discrepant cell does not support a
directional claim, so the verdict is `RESOURCE_COMPARISON_UNRESOLVED` under the
preregistered rule rather than `DUAL_PRESENTATION_A_CHEAPER`.

**Transport overhead dominates.** Transport costs `1288` ops against `16–40` ops
for direct computation — roughly 40–80x. On this observable, computing directly
on the target side is far cheaper than computing on the dual side and
transporting, whichever side one starts from.

## Controls

* **Gauge control** — internal `U(m)` rotations leave `P` invariant to `8.9e-16`
  and therefore leave every physical prediction identical (O8).
* **Rank control** — the full rank sweep `m in {2,...,16}` is the smaller fixed
  Hardy baseline.
* **Low-rank learned control** — included at every `m`, not only the canonical one.
* **Distillation** — not run; no trained high-rank advantage exists to compress.
* **Historical CK/Wakimoto budgets** — not used as primary physical controls,
  per P0/R1.
* **Equal-NK nondual calibration** — not invoked; no semantic transport map was
  invented for it.

## Test Two

Not imported: the collaborator's artifact was not present at run time.
`test_two_imported = false` is recorded in `SUMMARY.json`. Nothing here was tuned
in response to Test Two findings.
