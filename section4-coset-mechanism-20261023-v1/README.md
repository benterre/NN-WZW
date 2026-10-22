# Focused Section 4 stress mechanism reconstruction

Read [NUMERICAL_NOTE.md](NUMERICAL_NOTE.md) for executed results, definitions,
source hashes, sampled-grid margins, scope and limitations.

This directory reconstructs the unavailable collaborator diagnostic using the
unchanged current readouts, compiler, shared-frequency evaluator and radial
integrator. It introduces no new numerical backend or regulator optimization.

From the repository root, using its existing `.venv`:

```powershell
.\.venv\Scripts\python.exe section4-coset-mechanism-20261023-v1/stress_decomposition.py --stage gaussian
.\.venv\Scripts\python.exe section4-coset-mechanism-20261023-v1/stress_decomposition.py --stage grid --workers 4
.\.venv\Scripts\python.exe section4-coset-mechanism-20261023-v1/check_kernels.py
.\.venv\Scripts\python.exe section4-coset-mechanism-20261023-v1/plot_mechanism.py
.\.venv\Scripts\python.exe section4-coset-mechanism-20261023-v1/write_numerical_note.py
.\.venv\Scripts\python.exe section4-coset-mechanism-20261023-v1/install_manuscript.py
& .\section4-coset-mechanism-20261023-v1\build_manuscript.ps1
.\.venv\Scripts\python.exe section4-coset-mechanism-20261023-v1/verify_delivery.py
```

`--smoke --output section4-coset-mechanism-20261023-v1/smoke` on either integration
stage selects two pairs and a small grid. Progress Relay uses the trusted local
wheel installed in `.venv` and the existing private environment variables. No
credentials are written to this directory. Workers report through the parent.

The installer edits the actual sibling `WZW-project-notes/draft.tex`, includes
the two LaTeX fragments, copies only the new figure assets, saves an exact source
backup, and exports a scoped `manuscript.patch`. Its optional `--manuscript`
argument selects another manuscript folder. Authors and existing figures remain
unchanged. The build script uses the existing MiKTeX installation; the complete
draft retains unrelated pre-existing citation/reference warnings.

After checking the numerical outputs and rendered manuscript, rerun verification
with `--visual-reviewed` to record that manual review. Then delete disposable
per-pair arrays, full grid arrays and coefficient caches with:

```powershell
& .\section4-coset-mechanism-20261023-v1\cleanup_generated.ps1
```

The cleanup script verifies resolved paths, rejects reparse points and writes
checksums before removal. It only touches this study's `raw/`, `smoke/`
and Python bytecode cache.
Final figures, compact audit findings, input protocols, sources and provenance
remain. Raw numerical data are ignored by Git and are not uploaded. Reproducing
the full grid requires fresh integration because its arrays were deliberately
deleted, rather than silently retrieved from an old dataset.
