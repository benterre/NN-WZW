# Section 4: local calibration and computational dependence

This is the bounded continuation of the installed stress-mechanism study,
not another full campaign. The actual included manuscript is the sibling
WZW-project-notes/draft.tex; its existing comment block and authors are
preserved. Updated wrapper exports and their patches show precisely
where the new main and appendix fragments are included. The exact final
synthesis remains once in the main wrapper.

Read [NUMERICAL_NOTE.md](NUMERICAL_NOTE.md) for findings and limitations,
[PROTOCOL.json](PROTOCOL.json) for frozen banks/metrics/settings and source
compatibility, and [DELIVERY_VERIFICATION.json](DELIVERY_VERIFICATION.json)
for the full-build and pre-deletion checks. Final figures have axes and ticks
only; captions in LaTeX provide keys and operating points.

## Reproduce

Run from the NN-WZW repository root, on CPU, using its actual .venv.
The Progress Relay integration contract is the local guide required by
AGENTS.md; use its trusted wheel and existing environment credentials.
Do not put credentials in arguments or source. Ordinary computation
tolerates relay outages.

~~~powershell
.\.venv\Scripts\python.exe section4-local-calibration-20261023-v1/reproduce.py smoke
.\.venv\Scripts\python.exe section4-local-calibration-20261023-v1/reproduce.py integrals --workers 4
.\.venv\Scripts\python.exe section4-local-calibration-20261023-v1/reproduce.py analysis
.\.venv\Scripts\python.exe section4-local-calibration-20261023-v1/reproduce.py sampling
.\.venv\Scripts\python.exe section4-local-calibration-20261023-v1/render_figures.py
.\.venv\Scripts\python.exe section4-local-calibration-20261023-v1/install_manuscript.py
& .\section4-local-calibration-20261023-v1/build_manuscript.ps1
.\.venv\Scripts\python.exe section4-local-calibration-20261023-v1/verify_delivery.py
~~~

The installer checks reviewed draft/included-wrapper baselines,
makes exact backups, and leaves draft.tex unchanged. To use a later draft,
inspect its includes and source differences before updating these checks.
The build helper uses the current sibling manuscript/bibliography,
MiKTeX, and a private output directory. A new baseline comparison must be
saved as build/baseline-current.log before installing into a different
manuscript state. The delivered verification preserves this run's comparison.
After manually reviewing rendered pages, run the verifier with
--visual-reviewed; this flag records inspection, it does not perform it.

The optional response stage repeats geometry and centered coordinate controls
using existing integrals. No command reruns a heatmap, regulator search,
Gaussian stress decomposition, broad excluded-quartic campaign or timing
workers. Historical all-stage entry points are deliberately not called.

The private raw/ tree temporarily holds compiled programs, integrated
coefficients, dense Jacobians, direction vectors and trajectories. After
numerical and visual verification, run:

~~~powershell
& .\section4-local-calibration-20261023-v1/cleanup_generated.ps1
~~~

It checks resolved paths/reparse points, deletes only this study's disposable
outputs, and retains checksums in RAW_DATA_DELETION.json. Compact findings,
small spectra/covariance summaries, source, frozen protocol, patches and final
figures remain. No numerical datasets or caches belong in Git.
