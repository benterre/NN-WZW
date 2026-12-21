# Executed commands and reproduction

The source identities are in `SOURCE_IDENTITIES.json`; the actual Python/NumPy/SciPy/Torch/BLAS environment is in `ENVIRONMENT.json`. All numerical invocations set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. They ran locally in foreground tool sessions; none was detached. The recovery operation used `git show cbf98f4:path` into a separate directory, without a checkout/reset or modifying the repository.

From this directory:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python scripts/check_saved_provenance.py
python scripts/audit_fusion_partitions.py
python scripts/check_features_and_reuse.py
python scripts/reanalyse_scores.py
python scripts/check_alignment.py
python scripts/check_compression.py
python scripts/check_flag_geometry.py
python scripts/check_frozen_inputs.py
python scripts/score_grouped.py
python scripts/verify_grouped_execution.py
python scripts/revise_manuscript.py
python scripts/check_manuscript.py
python scripts/build_report.py
```

`bash RUN_CHECKS.sh` runs these without neural training and records logs. It reproduces analyses from the included original records and scores from the included final checkpoints/predictions. It regenerates report/output files and their timing records, so their hashes may differ from the delivered manifest after execution. `check_saved_provenance.py` additionally uses local Git history when available; set `NNWZW_SOURCE_REPO` to the source repository on another machine. The LaTeX syntax harness needs `pdflatex` and standard packages. It is not a complete canonical-manuscript asset/bibliography build.

The **separate authorized training invocation**, actually executed twice for the same frozen problems to repair access isolation, was:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_grouped_correction.py > logs/grouped_training.log 2>&1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/score_grouped.py > logs/grouped_scoring.log 2>&1
```

Do not run this merely to audit the package. To reproduce training, first copy the package to a separate destination to preserve delivered results. The final script reads target weights/orbits/theta from `new_grouped/public_metadata_q*.json`, constructs source fusion data only, and writes all predictions before the separate scorer reads target coefficients. The original pre-result protocol and first run are preserved in `new_grouped/initial_loader_verification_run/`; the final protocol discloses the post-result implementation-only access amendment. `access_hardening_comparison.json` records zero prediction difference and the total 260 fit executions for 130 distinct training problems. No additional random trials are implied.

To apply manuscript changes, copy the canonical baseline from `original/handoff/` and apply either the combined patch or both disjoint component patches:

```bash
patch -p1 < /absolute/path/to/manuscript/COMBINED.patch
```

The target filename is `CANONICAL_DRAFT_20261104.tex` with SHA256 `2b5e542c2e650aa00b748e60a80e7fa8b0a897dad09501ce2094ec0c4bfd7219`. No rebase to different bytes is claimed. `manuscript/CANONICAL_REMEDIATED.tex` is already composed for review.

Historical optimized compression/projector evaluations and original heldout per-cell scores cannot be replayed without their missing old Q/checkpoints/280-row CSV. Running old training drivers would generate new experiments, not recover those artifacts, and is not part of `RUN_CHECKS.sh`.
