# Phase 2b: Test Two

- [Comprehensive report](REPORT.md)
- [Collaborator summary](COLLABORATOR_SUMMARY.md)
- [Frozen protocol](protocol.json), [channel-basis repair](gauge_repair_protocol.json), [first follow-up](followup_protocol.json), [domain-wide constraint repair](global_constraint_protocol.json)
- Final baseline evidence: [results/main_v2/results.json](results/main_v2/results.json)
- Final high-precision and equation-repair evidence: [results/followup_final/results.json](results/followup_final/results.json)
- Source: [run_test_two.py](run_test_two.py), [followup.py](followup.py), [tests](test_test_two.py)

The complete original checkpoint inputs are preserved in `source/`, with hashes in `SOURCE_MANIFEST.json`. Additional original regression-test fixtures are listed separately in `TEST_FIXTURE_MANIFEST.json`. These files are source evidence, not new Phase 2b findings. Original source programs under `source/` and historical versions under `versions/` are retained verbatim and should not be mistaken for newly instrumented runnable entry points.

Run the current scripts from the repository root using its `.venv`, as documented in the report. The original benchmark arrays in `main_v1` are intentionally retained as hash-checked follow-up inputs. The final baseline `main_v2` corrects projection-residual arithmetic and names M6's absolute bound accurately; it leaves the target arrays unchanged. `followup_v2` repeats the first repair after a source-archive newline check interrupted an attempted edit; it introduces no new method. `followup_v3` adds domain-wide constraints and the high-precision CAR kernel. `followup_final` additionally measures the exact label-to-prediction noise amplification. No older result is overwritten.

Progress Relay uses the existing project environment and shared progress helper. Live connection, lifecycle, and shutdown checks are in the three `relay_*.json` records. Viewer display has not been confirmed.
