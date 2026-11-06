# Reproduce the 255-width calibration comparison

Use the project's `.venv` from the repository root, on CPU:

~~~powershell
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/run_grid.py smoke
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/run_grid.py integrals --workers 4
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/run_grid.py check-cache
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/run_grid.py fit
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/verify_results.py
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/summarize.py
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/plot_grid.py --legend-right
~~~

The exact grid is `unique(rint(geomspace(1,1000000,301)).astype(int64))`:
255 distinct integer widths, 510 fresh fits, no gap filling or old anchors.
The current finite-width evaluator and bounded optimizer are unchanged imports.
PROTOCOL.json freezes the complete settings, masks, banks, factors and source
identifiers. Only output roots are redirected in memory. Width-independent
coefficients are reused; optimizer state is never carried between widths.

REPORT.md explains the findings and limitations. RESULTS.json retains all
unrounded F/H/V before/after values, ratios, final gains and stopping outcomes;
ALL_WIDTH_VALUES.md is a text rendering of all 1530 summaries. The two appendix
tables are compact summaries of this new set alone. The line-only vector PDF
and PNG are in figures/. The original response-spectrum PDF is reused without
modification from section4-local-calibration-20261023-v1.

The later user-requested figure-only revision adds a right-hand legend for
W/C colors and fitted/validation line styles. `--legend-right` reproduces it
from saved summaries, without any numerical experiment or manuscript-source
edit. Omitting that flag reproduces the earlier panel without a legend.
LEGEND_PLOT_VERIFICATION.json and LEGEND_REVISION.json record this revision;
the original campaign verification and installation records remain historical.

The drivers use the installed local Progress Relay wheel through the existing
project helper, one reporter at entry and parent-owned progress tasks. Keep
PROGRESS_RELAY_URL and PROGRESS_RELAY_PRODUCER_TOKEN in the process environment;
do not put their values in commands or files. Ordinary relay outages do not
abort physics calculations. No GPU is used. Numeric worker threads are capped
at one in the driver.

For the reviewed actual draft, the guarded installer preserves source/figure
backups, line endings, authors and unrelated edits:

~~~powershell
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/update_manuscript.py
& .\section4-calibration-loggrid-20261106-v1/build_manuscript.ps1
~~~

The installer is specific to the saved manuscript baseline and its three
uncommented pasted alternatives. Review later draft edits before adapting its
baseline guard. manuscript.patch is the reviewable integrated source edit.
Build output remains local, outside Git. The actual external draft is updated;
this repository retains its patch, installation record and figure assets.

Render and inspect affected pages at print size. Then run the delivery verifier
with the page numbers actually inspected, and the guarded scoped cleanup:

~~~powershell
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/verify_delivery.py --visual-pages 41 42 45 46 49 50 51 67 68 71 72 74 95
& .\section4-calibration-loggrid-20261106-v1/cleanup_generated.ps1
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/verify_delivery.py --after-cleanup
.\.venv\Scripts\python.exe section4-calibration-loggrid-20261106-v1/record_provenance.py
~~~

Residual verification must precede cleanup. It cannot be rerun from compact
scalar findings alone: first regenerate integration and fits if raw files have
been removed. Source/hash/build checks remain reproducible after cleanup.

PREPARATION_PROVENANCE.json distinguishes coefficient preparation before the
user's 255-width correction from the final, newly executed fits. Retained
execution durations are not benchmark measurements. No dataset, numerical
array, trajectory or compiled cache is committed.
