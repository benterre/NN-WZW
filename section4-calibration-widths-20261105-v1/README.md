# Seven-width amplitude-calibration extension

REPORT.md summarizes the results. RESULTS.json saves all new F/H/V before/after
RMS values and ratios. WIDTH_RESULTS.md also includes the explicitly reused
256/4096 points. The original L=256 response panel remains unchanged.

Run from the NN-WZW repository root in the actual project environment:

~~~powershell
.\.venv\Scripts\python.exe section4-calibration-widths-20261105-v1/run_widths.py smoke
.\.venv\Scripts\python.exe section4-calibration-widths-20261105-v1/run_widths.py integrals --workers 4
.\.venv\Scripts\python.exe section4-calibration-widths-20261105-v1/run_widths.py check-old
.\.venv\Scripts\python.exe section4-calibration-widths-20261105-v1/run_widths.py fit
.\.venv\Scripts\python.exe section4-calibration-widths-20261105-v1/verify_results.py
.\.venv\Scripts\python.exe section4-calibration-widths-20261105-v1/write_tables.py
.\.venv\Scripts\python.exe section4-calibration-widths-20261105-v1/plot_ratios.py
~~~

The old numerical modules and optimizer are imported unchanged; only their
output roots are redirected in memory. The frozen PROTOCOL.json verifies
source/settings compatibility. Each fit creates a separate zero vector,
never using the preceding width's fitted gains. CPUs only, one math thread
per worker. Existing credentials are read from the process environment;
ordinary runs tolerate transient relay outages.

The plot retains all seven new widths plus both earlier widths, preserving
the known C4096 deterioration. Earlier points are reused fits, checked at
their saved gains, not newly trained cases. No subset is selected for display.
PLOT_PROTOCOL.json records this explicitly.

For the reviewed actual manuscript baseline:

~~~powershell
.\.venv\Scripts\python.exe section4-calibration-widths-20261105-v1/update_manuscript.py
& .\section4-calibration-widths-20261105-v1/build_manuscript.ps1
~~~

Before updating a different manuscript, inspect its active inline sections,
save a baseline build, and update the installer's baseline guard only after
reviewing the differences. This installer preserves unchanged line endings
and exact author text, and creates a source/figure backup before mutation.
The committed manuscript.patch is the reviewable source edit; the external
draft and full compiled PDF are not uploaded as numerical datasets.

After the residual and print-size visual checks:

~~~powershell
& .\section4-calibration-widths-20261105-v1/cleanup_generated.ps1
~~~

The guarded cleanup removes only this study's disposable data and caches,
preserving source, scalar findings, final parameters, frozen settings, figures,
verification records and unrelated campaigns. The residual verifier must run
before deletion; after cleanup, rerun integration/fit stages before attempting
a new residual-level verification.
