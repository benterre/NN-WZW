# Generated-data cleanup, 22 October 2026

The user authorized deletion of all generated research data throughout the
working directory, superseding earlier instructions to retain raw results.
The full scan visited every accessible directory without following junctions:
195,587 files, 35.47 GB, with no scan errors. All junction targets were inside
the workspace and their real directories were included in the scan.

145,816 original generated files, totalling **31.05 GB**, were removed.
This includes numerical arrays, whole-network samples, checkpoints, trained
weights, compiled contraction/readout caches, archived bundles, generated
PNG/PDF/WebP plots, HTML galleries, numerical JSON/CSV outputs, browser-test
caches, logs and build products. Temporary cleanup inventories were also
discarded after verification. Notebook embedded results were cleared in the
three individually inspected notebooks; code, markdown, metadata and
execution counts were verified unchanged.

The largest original areas were:

| Area | Original size | Main disposable contents |
|---|---:|---|
| `width-alpha-analysis/` | 16.11 GB | Plots, reconstructed campaigns, numerical tables, DAG/readout caches |
| `level-rank-metric/` | 12.64 GB | Width/alpha atlas images, archives, derivative galleries and result arrays |
| `output/` | 1.84 GB | Direct-action/HMC samples and numerical follow-ups |
| `current-direct-coset-20261022-v1/` | 0.33 GB | Fresh study arrays, compiled programs, sampling data and generated panels |
| `tmp/`, `data/`, `figures/`, other output folders | Remaining generated files | Temporary audits, arrays, plots and build products |

Source code, input protocols/configuration, manuscript sources, text reports,
dependencies and provenance hashes remain. The original reanalysis source
and report are pinned by commit `9c70ca0`; its result inventory records the
deleted output hashes. Data links in older reports are now regeneration
targets. A saved-data-only plotter requires its upstream numerical stage to
be rerun. No old simulation was rerun simply to replace deleted files.

The remaining workspace is approximately **4.43 GB**: about **3.85 GB** for
the actual Python environment and **0.51 GB** for Git history/metadata, with
roughly 70 MB for source, configuration and text documentation. These runtime
and repository files were preserved. Git history was not rewritten.

## Regeneration and verification

The current TT plotting/diagnostic interface now regenerates its exact
64+16 ordered pairs and original alpha/width grids in RAM from the frozen
campaign protocol and seed. Before deletion, every generated array was
compared exactly with the saved grid. Missing TT readout pickles are
recompiled on demand from the unchanged current field/readout compiler.
Both W/C shared expressions matched the saved expressions exactly before
deletion. The same cache-free interface passed after deletion, including
an actual small finite-annulus evaluation. No normalization, stress lift,
regulator, ensemble sharing rule or scientific operating point changed.
All six frozen current numerical source hashes still match.

Fifteen focused CPU tests passed after deletion in 36.50 seconds. Separate
live Progress Relay tests for known/unknown totals, worker failure,
cancellation and bounded shutdown passed; the actual regeneration checks
also connected and flushed. Viewer display remains unconfirmed. The initial
blanket notebook-output rewrite was rejected by automatic review; the
narrowed operation inspected the three exact notebooks, held their original
bytes in memory for rollback, and verified that only outputs changed.

```powershell
.\.venv\Scripts\python.exe cleanup-20261022-v1/verify_regeneration.py
```

`regeneration_recipe.json` records array hashes and the seed, not the arrays.
`cleanup-result.json`, `scan-status.json` and `tree-deletion-status.json`
record aggregate deletion/safety checks. Repeating the numerical study uses
the command order in `current-direct-coset-20261022-v1/README.md`; its generated
files can be discarded afterwards. To repeat a storage audit and inspect a
new deletion plan:

```powershell
./cleanup-20261022-v1/scan.ps1
./cleanup-20261022-v1/cleanup.ps1
```

The optional `-Apply` switch performs the classified deletion. The executed
cleanup additionally used `finish_cleanup.ps1` to remove wholly disposable
trees efficiently: every extant descendant had to be in the audited file
whitelist, and any unknown file or reparse point blocked that tree. All
absolute mutation targets were checked to stay inside the workspace; `.git`
and `.venv` were protected. The 468 checked trees completed without errors.
The temporary inventory/candidate files are not needed after completion and
are excluded from Git.
