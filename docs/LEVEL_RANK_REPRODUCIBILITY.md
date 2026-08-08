# Level-rank reproducibility

Collaborator-facing guide to the capacity, alignment and transfer experiments.
You do not need the exploratory campaign history to reproduce the final claims.

## What this reproduces

| stage | what it establishes | cost |
|---|---|---|
| **capacity audit** | how architecture-native cost redistributes under level-rank swap: primitive channels `2NK` are invariant, current width `N²−1` and evaluation cost `N²K` are not | NUMERICAL / CHEAP |
| **alignment atlas** | four-pair exact atlas: `Aut(M)`, the alignment quotient `S_Q/Aut(M)`, the full distortion spectrum, exact alignment-identification complexity `m*`, and the task-tolerant `m_ε` phase diagram | FINITE ENUMERATION |
| **gauge certificate** | the certified bridge is covariant under independent semantic relabellings, and every atlas invariant is gauge-invariant | FINITE ENUMERATION |
| **gauge transfer** | exact label transport plus a ridge student under randomized semantic gauges | NUMERICAL / CHEAP |
| **final MLP confirmation** | with a fixed small MLP, certified alignment materially beats convention-blind and wrong alignment, and an optimally calibrated generic alignment recovers it after paying `m*` | TRAINING / EXPENSIVE |

## Quick start

```bash
pip install -r requirements.txt
export NNWZW_EXPERIMENTS=/path/to/nnwzw_experiments   # see "Backend" below
pytest -q
python scripts/run_level_rank_reproducibility_smoke.py
```

The smoke command is the recommended first thing to run. It takes well under a
second and checks the structural backbone of every final claim without any
neural retraining: all four certified pairs load, the capacity laws hold, `Θ`
intertwines each semantic tensor, `Aut(M)` and the alignment-class counts
reproduce, `m*` reproduces as **1, 1, 2, 3**, `SU(3)₄ ↔ SU(4)₃` has **60**
alignment classes, `Θ^σ = σ_R Θ σ_L⁻¹` holds, and the atlas invariants survive
the semantic gauge.

### Backend

These experiments read a frozen pre-discovery backend tree, `nnwzw_experiments`,
which is a **separate repository** and is not vendored here. Its location is
resolved, never hard-coded:

1. `--experiments-root /path/to/nnwzw_experiments`
2. `$NNWZW_EXPERIMENTS`
3. a sibling directory of this repository

If none resolves, every runner fails immediately with the paths it tried.
Backend certification artifacts are SHA-256 pinned in each campaign's outputs.

## Canonical commands

Every runner has `--help`, deterministic defaults, `--out`, `--skip-existing`,
`--overwrite`, a seed where stochastic, a printed cost class, a one-line final
status, and a nonzero exit code on any failed certification or control. None
overwrites frozen results without `--overwrite`.

```bash
python scripts/run_level_rank_reproducibility_smoke.py   # EXACT / CHEAP        ~0.2 s
python scripts/run_level_rank_capacity_audit.py          # NUMERICAL / CHEAP    ~1 min
python scripts/run_level_rank_alignment_atlas.py         # FINITE ENUMERATION   ~25 s
python scripts/run_level_rank_gauge_certificate.py       # FINITE ENUMERATION   ~1 s
python scripts/run_level_rank_gauge_transfer.py          # NUMERICAL / CHEAP    ~1 min
python scripts/run_level_rank_gauge_confirmation.py      # TRAINING / EXPENSIVE  see below
```

`run_level_rank_gauge_certificate.py --full-enumeration` enumerates the entire
gauge group even for `Q = 5` (14 400 gauges, minutes) rather than the
deterministic sample.

### Expensive learning reproduction

**The final MLP confirmation is expensive.** The frozen run took **~2906 s on
the original environment** — quoted as provenance only, not as a guaranteed
runtime. It refuses to overwrite the frozen campaign unless you pass
`--overwrite`.

```bash
python scripts/run_level_rank_gauge_confirmation.py --smoke      # ~1 min, path check only
python scripts/run_level_rank_gauge_confirmation.py --overwrite  # full run
```

`--smoke` runs one gauge, one split seed and one init seed. It exercises the
whole code path and all nine controls; it does **not** reproduce the reported
numbers.

## Model configuration

The final confirmation used the previously frozen symmetric-triple MLP:

* local primary encoder → **24**
* permutation-symmetric triple polynomial map
* head → **32** → scalar
* Adam, 500 epochs, learning rate 0.02, `full_local` features, no learned adapter

The canonical source of these values is
`scripts/run_level_rank_triple_learning_v1.py`, read at runtime by
`nnwzw.levelrank.models.frozen_mlp_config()` so the config cannot drift from the
run it describes. An earlier mission prompt sketched 16 / 24; that was never the
configuration of any reported run. **No hyperparameter search was performed.**

Model selection uses a held-out fraction scored against the same labels the
model trains on — exact source labels for a teacher, transported pseudo-labels
for a student — so no target evaluation label can enter.

## Concrete permutations versus alignment classes

The most important invariant in this code base.

For **exact tensor quantities** — distortion, disagreement sets, `m*`, the `m_ε`
diagram, calibration survivors — quotienting by `S_Q/Aut(M)` is correct, and
`alignment.canonical_class` does it.

For **learned transport** it is wrong:

> Aut-equivalent permutations have identical exact tensor action up to semantic
> automorphism, but an imperfect learned teacher need not be `Aut(M)`-invariant.

So `CERTIFIED` uses `Θ^σ` itself, `BLIND_IDENTITY` uses the literal identity
permutation, and every learned cache is keyed by the concrete pulled-back
permutation `σ_R⁻¹ π σ_L` via `models.student_cache_key`. The regression guard is
`tests/level_rank/test_concrete_permutation_semantics.py`, which also records a
useful piece of provenance: on `SU(3)₄ ↔ SU(4)₃` the *ridge* teacher happens to
be `Aut`-invariant to machine precision, which is exactly why the ridge campaign
never exposed the defect and the MLP campaign did.

## Output locations

```
campaigns/
  level_rank_capacity_v1/                    capacity audit
  level_rank_alignment_atlas_v1/             four-pair exact atlas
    distortion_spectra/                        one CSV per pair, all classes ranked
    epsilon_phase_diagrams/                    exact piecewise-constant m_eps
  level_rank_gauge_transfer_v1/              gauge certificate + exact/ridge transfer
  level_rank_gauge_transfer_confirmation_v1/ final MLP confirmation
```

Each campaign directory holds `manifest.json` (inputs, seeds, pinned hashes),
`summary.json` (every headline number, gates and controls), topic CSVs, and
`report.md` (the prose reading). Directories from earlier exploratory campaigns
are retained for provenance and are described in `campaigns/README.md`.

## Claim boundaries

* **Four certified pairs only**, all with `Q ≤ 5`. Nothing is claimed for any
  pair whose affine/primary sides or cominimal bridge are not certified.
* **Two pairs pass the downstream learnability gate** (`SU(5)₂ → SU(2)₅` and
  `SU(4)₃ → SU(3)₄`). The other two remain in the exact structural atlas and are
  marked `PAIR_NOT_LEARNABLE` for the frozen downstream task.
* **No scaling law.** Every family statement is a finite exact statement about
  these four pairs; nothing is extrapolated.
* **No generic model-compression claim.** The resource statement is "matched
  error at lower local presentation cost", and it carries scope.
* **Backend semantic quantities are not neural outputs.** The orbit-fusion
  tensors, `Θ`, `Aut(M)` and every alignment quantity are exact combinatorics
  from the frozen backend. "Neural affine/primary certification" is the quoted
  name of a backend artifact, never a description of a tensor.
* `H_align` is `log₂` of a finite count of alignment classes — not mutual
  information, not bits per observation.
* The certified bridge is not a better predictor than a correctly calibrated
  generic one; it is the same predictor obtained for zero target-side
  calibration cost.

## Terminology

Use: **blind identity baseline**, **certified semantic alignment**, **target-side
calibration cost**, **exact alignment-identification complexity**,
**task-tolerant alignment complexity**, **local presentation cost**, **concrete
alignment representative**.

Avoid: "identity = no alignment" (the identity permutation *is* `Θ` on three of
the four pairs, so it is a labelling convention, not a null alignment); "duality
improves the predictor intrinsically"; "`m*` is a universal sample-complexity
bound" (it is exact identification complexity for these tensors); "alignment
class is sufficient for learned transport"; "model compression".
