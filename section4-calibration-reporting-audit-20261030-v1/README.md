# Reporting-only audit

Read REPORT.md and the single RECONCILED_TABLE.md. MEMBERSHIP.json contains
exact masks, ordered entries, positions and factors. RECONCILED_SUMMARIES.json
contains the unrounded retained scalar findings, newly divided ratios and
internal aggregation checks. AUDIT.json records provenance and missing archives.

~~~powershell
.\.venv\Scripts\python.exe section4-calibration-reporting-audit-20261030-v1/audit.py
~~~

This command parses sources and reads existing records; it never imports the
numerical drivers, calls freeze(), constructs an evaluator or reruns training.
Its pure engineering-factor function is extracted from the retained source.
It changes only this audit directory. It prints one final summary without a
progress-reporting integration.

The original residual arrays are absent. This audit cannot and does not claim
to recompute their endpoint RMS values from residual vectors. It recomputes
ratios and scalar aggregation identities from the existing full-precision
summaries and attributes the prior pre-cleanup checks separately.

APPENDIX_REPLACEMENT.tex and SECTION4_REPLACEMENT.tex are minimal proposed
LaTeX replacements. They have not been installed in or compiled with the actual
manuscript. All original study records and manuscript files remain unchanged.
