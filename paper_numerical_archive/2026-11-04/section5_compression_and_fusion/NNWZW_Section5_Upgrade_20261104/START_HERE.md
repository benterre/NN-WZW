# S5-T2 / S5-C2 executed evidence release — 4 November 2026

The frozen campaign is complete. Adaptive finite Galerkin compression passes C1
in SU(2)3 (8,6) and SU(3)2 (6,6). T1 fails in the declared public-algebraic
information regime; T2, C2 and C3 are not established. C0 is scoped to a fixed-lift
Galerkin approximation: exact compressed null descent fails. Read
[FINAL_REPORT.md](FINAL_REPORT.md) before interpreting the tables.

The original repository, saved experiments and remediation were preserved.
`inputs/` holds immutable copies, `development/` holds every pilot and failed
attempt, `confirmatory/` holds new frozen executions, and `scoring/` and `replay/`
hold generated evaluations. The unapproved previous manuscript is a named input,
not an approved baseline. See `inputs/SOURCE_IDENTITIES.json` and the protocols.

## Environment and setup

Executed with Python 3.11.11, NumPy 1.25.2, SciPy 1.11.4, and CPU Torch
2.0.0.post101, macOS 27.0 x86_64. Exact configuration/BLAS identities are in
`inputs/ENVIRONMENT.json`. The Torch build is a local distribution build; its
exact wheel is not bundled. Upstream CPU Torch 2.0.0 is the corresponding public
release, but an alternative platform/build must pass the supplied numerical
tolerances and is not promised bitwise identity. Numerical sources, tensors,
checkpoints, reference/Ward/lift data and the recovered fusion backend are all
bundled. There is no external experimental data/cache requirement.

Use the original environment if available, or prepare a separate one:

```sh
python3.11 -m venv /tmp/nnwzw-replay-env
/tmp/nnwzw-replay-env/bin/python -m pip install numpy==1.25.2 scipy==1.11.4 torch==2.0.0
```

The remaining commands use `python` from that environment. Run them from the
extracted campaign directory. Set these before any numerical command:

```sh
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

Manuscript checks also require `patch` and `pdflatex` (TeX Live, including
amsmath/amssymb/mathrsfs/booktabs/geometry/graphicx and the dependencies of the
bundled jheppub style). No TeX installation is needed for numerical replay alone.
All 20 original graphics are missing. The real full build is therefore recorded
as failed; only the Section 5/methods syntax harness compiles. No placeholder
graphics or independent collaborator reproduction are claimed.

## Verify immutable release, then replay in a working copy

Verify the external ZIP checksum using the sidecar next to the ZIP. After
extraction, verify every listed file without changing evidence:

```sh
python src/verify_manifest.py
```

Make a separate working copy before generating outputs. For example, from the
parent of the extracted directory:

```sh
cp -R NNWZW_Section5_Upgrade_20261104 /tmp/NNWZW_Section5_Upgrade_work
cd /tmp/NNWZW_Section5_Upgrade_work
/usr/bin/time -p python src/reproduce_saved.py
```

The suite first verifies the manifest, then runs integrity checks, deterministic
capability materialization checks, two production-worker negative access tests,
all 4500 neural checkpoints, all 105 compression frames, the source kernel and
58,800 score rows, the active-reduction corruption check, explicit mixed-mode
structure/central relations and the exact Fock-CAR fixture, and manuscript patch/
syntax checks. It performs **zero new training**. Logs and measured child CPU,
wall and peak replay memory go to `fresh_replay_logs/`. Replay outputs overwrite
only the working copy's derived records. The original manifest is not expected
to match that modified copy afterward. Verify the untouched extracted release
again separately.

For numerical checks without TeX, use these individual commands in the working
copy (omit only `verify_manuscript.py`):

```sh
python src/verify_release_integrity.py
python src/materialize_capabilities.py
python src/verify_capabilities.py
python src/replay.py transfer
python src/replay.py compression
python src/verify_kernel_and_scores.py
python src/verify_active_reduction.py
python src/verify_structure.py
python src/verify_manuscript.py
```

## Frozen execution, scoring and resume

These are the actual runners. Use a further disposable working copy: they can
rewrite manifests/preparation timings/seals even when fits are already complete.
They never imply new prospective evidence after the outcomes are known.

```sh
/usr/bin/time -p python src/run_confirmatory.py transfer
/usr/bin/time -p python src/run_confirmatory.py compression
python src/query_broker.py
python src/score_transfer.py
python src/score_compression.py
python src/replay.py transfer
python src/replay.py compression
python src/adjudicate.py
python src/integrate_manuscript.py
python src/verify_manuscript.py
python src/build_release_report.py
```

Both runners verify frozen dependency hashes. Transfer resumes at the first job
without `run_record.json`; compression resumes at a fit without `run.json`.
Complete fits are loaded rather than retrained. Never use a partial failed
directory as a completed job or delete preserved failed attempts. If a completed
checkpoint is damaged, restore it from the verified archive. To reproduce
training rather than resume, remove only the corresponding *generated*
`confirmatory/transfer`, `confirmatory/transfer_capabilities`,
`confirmatory/compression`, manifests and seals in a dedicated working copy;
retain protocols, inputs, partitions, calibration pools and all development
records. Run both campaigns before any scoring. The code executes serially by
default; the original campaign used at most two training processes, each with
one BLAS/OMP thread. The fixed matrix is 300 transfer jobs / 4500 neural fits and
75 compression optimization fits / 4800 gradients. No additional settings or
seeds are authorized by these replay instructions.

Query requests are produced by the guarded policy process before the trusted
calibration broker reads responses. Public algebraic information already gives
a singleton map; every curve is flat and no target response trains a student.
The full transcripts distinguish repeated benchmark calls from distinct units.
Re-running the broker is another local replay, not additional independent data.

`freeze.py` refuses to overwrite the existing freeze. A different design needs
a versioned campaign, new protocol and separately disclosed outcome knowledge.
Do not run Stage A or pilot scripts inside immutable `inputs/`. They are supplied
for inspection/reproduction in disposable copies; their original outputs and
failures are retained. `materialize_capabilities.py` verifies by default;
`--write` is only for reconstructing generated capabilities in a new copy.

Compression wall/CPU and artifact sizes are retained. Transfer per-worker CPU
and confirmatory per-fit peak memory were not collected. Stage A and fresh replay
memory are separately labelled; they do not substitute for training measurements.
No runtime or memory-saving claim is established.

## Manuscript and evidence map

- `CLAIM_LEDGER.md/json`: every experimental assertion, scope, evidence and verdict.
- `EVIDENCE_INDEX.md/json`: data, functions and replay associated with each gate.
- `UNROUNDED_TABLES.csv/json`: current primary and secondary numerical results.
- `OLD_VS_NEW_CONTROLS.json`: preserved historical/remediation and matched new controls.
- `manuscript/SECTION5_UPGRADED.tex`, `METHODS_APPENDIX.tex`: revised experimental prose.
- `manuscript/CANONICAL_UPGRADED.tex`: composed original canonical manuscript.
- `SECTION5_AND_METHODS.patch`, `DEPENDENT_CLAIMS.patch`, `COMBINED.patch`: separate
  and composed patches against canonical SHA256
  `2b5e542c2e650aa00b748e60a80e7fa8b0a897dad09501ce2094ec0c4bfd7219`.
- `REBASE_FROM_UNAPPROVED_CANDIDATE.patch`: separately verified against candidate
  SHA256 `d8e7187afad80bd138d20042034eac9877f9bc668f9cec93a9ddcbd35969666a`.
- `replay/manuscript_checks.json`, `logs/`: actual patch/build outcomes and logs.
- `replay/FRESH_EXTRACTION.json`: fresh-directory self-reproduction result.
- `PACKAGE_CONTENTS.json`, `SHA256SUMS`: release membership and file hashes.

The internal fresh-extraction record names the assembled archive tested before
adding that record and its logs. The external
`NNWZW_Section5_Upgrade_20261104_Release_Verification.json` sidecar identifies the
final ZIP and its final fresh-copy replay. This avoids a circular certificate
that purports to hash itself. Keep the ZIP checksum and verification sidecars
alongside the archive.

Patches are all under `manuscript/`. Both reader summaries and the five-part
contribution structure are retained with corrected claims. The unrelated final
analytical outlook is byte-preserved. The full manuscript/figure/bibliography
build and an independent collaborator's replay remain external follow-up items.
