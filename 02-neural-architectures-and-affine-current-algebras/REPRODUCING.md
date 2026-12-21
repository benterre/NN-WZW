# Reproduce the isolated CPU audit

Run from the `WZW-numerics` repository root in PowerShell. The script imports
no legacy Wakimoto/accelerator module. Existing output directories are
rejected; choose a fresh name for a replay.

```powershell
& .\.venv\Scripts\python.exe -m unittest 02-neural-architectures-and-affine-current-algebras.test_audit -v
& .\.venv\Scripts\python.exe -m 02-neural-architectures-and-affine-current-algebras.audit --output tmp/section2/replay_final --samples 4096 --widths 8 32 128 --seed 2026100111
& .\.venv\Scripts\python.exe -m 02-neural-architectures-and-affine-current-algebras.audit --output tmp/section2/replay_config1 --configuration 1 --samples 1024 --widths 32 --seed 2026100121
& .\.venv\Scripts\python.exe -m 02-neural-architectures-and-affine-current-algebras.audit --output tmp/section2/replay_config2 --configuration 2 --samples 1024 --widths 32 --seed 2026100131
```

The script reports progress locally with Rich.

Each run freezes `protocol.json`, writes its SHA256 before calculation,
records source byte hashes, and stores exact/spectral/finite-width results
and completion metadata. `exact.json` holds all ordered OPEs,
regular products, correlators, negative controls and the level table;
`spectral.json` holds integrals and endpoint bounds; `sampling.json` holds
the finite-law expectations, uncertainties and individual block means.
`supplemental_exact.json` records the independent unknown-coefficient solution,
normalization of the Sugawara numerator, and stress vacuum checks.

The actual 128-sample script smoke is preserved in `smoke_results`.
`results`, `results_v2` are earlier seed/development diagnostics, not the
final frozen code/source snapshot. The final authoritative result directories
are `results_final`, `results_config1`, `results_config2`.

The standalone wrappers concatenate the insertion/appendix and a small
verified reference list; they have no additional project dependencies.
The app's built-in LaTeX compiler failed to initialize in this environment.
The following existing local compiler commands verified the wrappers:

```powershell
pdflatex --disable-installer -interaction=nonstopmode -halt-on-error -output-directory=02-neural-architectures-and-affine-current-algebras 02-neural-architectures-and-affine-current-algebras/PAPER_CHECK.tex
pdflatex --disable-installer -interaction=nonstopmode -halt-on-error -output-directory=02-neural-architectures-and-affine-current-algebras 02-neural-architectures-and-affine-current-algebras/PAPER_CHECK.tex
pdflatex --disable-installer -interaction=nonstopmode -halt-on-error -output-directory=02-neural-architectures-and-affine-current-algebras 02-neural-architectures-and-affine-current-algebras/AUDIT_WITH_APPENDIX.tex
pdflatex --disable-installer -interaction=nonstopmode -halt-on-error -output-directory=02-neural-architectures-and-affine-current-algebras 02-neural-architectures-and-affine-current-algebras/AUDIT_WITH_APPENDIX.tex
```

No compiler or package was installed for this check. The longer draft retains
its own original project dependencies. `draft.before_audit.tex` is its exact
pre-edit backup; `draft.updated.tex` is the focused replacement. A final
artifact manifest records source/output hashes and the unchanged `WZW.tex`
hash, separately from the pre-edit source manifest.
