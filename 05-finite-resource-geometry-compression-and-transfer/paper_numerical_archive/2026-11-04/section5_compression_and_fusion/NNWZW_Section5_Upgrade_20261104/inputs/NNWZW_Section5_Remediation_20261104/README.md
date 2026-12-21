# NN-WZW Section 5 remediation

Start with [REMEDIATION_REPORT.md](REMEDIATION_REPORT.md) and [EVIDENCE_INDEX.md](EVIDENCE_INDEX.md).

- `original/`: immutable recovered sources and saved records, with commit/blob/SHA256 identities; `handoff/` contains the exact canonical baseline.
- `corrected/`: new audits/reanalyses of original evidence. Historical fusion partitions are explicitly code-derived reconstructions where contemporaneous manifests were not found.
- `new_grouped/`: prospectively fixed grouped correction, complete negative/poor outcomes, model reuse, predictions, small final checkpoints and access logs. The first loader-verification run and implementation-only amendment are preserved separately.
- `RECONCILED_TABLES.json` and `.csv`: unrounded numerical tables with derivation paths.
- `manuscript/`: complete revised Section 5, Section5 patch, separate narrow summary/discussion patch, combined patch and composed sources.
- `scripts/`, `RUN_CHECKS.sh`, `COMMANDS.md`, `logs/`: executable checks, commands and evidence of execution.

The new grouped correction does not establish a reliable unseen-group advantage. The privileged historical calibrated arm does not establish its claimed total observation budget. Original scores are preserved with narrowed interpretations. Missing original checkpoints/CSV are identified openly; no blanket PASS is asserted.

This is a source/data package, without rendered manuscript PDFs or large duplicated checkpoints. Small final corrective checkpoints are included for direct verification. Duplicate initial-run checkpoint binaries and the nested original evidence ZIP are omitted; their manifests and original workspace copies are retained. Use `shasum -a 256 -c SHA256SUMS` before running scripts to verify delivered bytes.
