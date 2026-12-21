# Historical split provenance

## What happened

W1A, W1B and the Benchmark F freeze generator originally built grouped folds by
ordering configurations with Python's built-in `hash()`. String hashing in
CPython is salted per process (`PYTHONHASHSEED`), so **each run drew a different
fold realisation**. This was found during W2R, not during W1A/W1B.

All prospective real-data split code now goes through
`nnwzw/realdata/splits.py`, which derives every ordering from SHA-256 and is
therefore independent of `PYTHONHASHSEED`, of the machine, and of the Python
build. A regression test constructs every split under several hash seeds and
requires byte-identical output.

## Why the historical artifacts were not regenerated

The committed `benchmark_freeze.json` records one particular fold draw. Every
W1A and W1B number was computed against that draw. Regenerating it — even
correctly and deterministically — produces a *different, equally valid* draw and
would silently invalidate the frozen verdicts. The committed file is therefore
treated as **frozen data provenance**, not as a regenerable output, and
`scripts/run_benchmark_freeze.py` now refuses to replace it. `--overwrite` is
deliberately insufficient; changing the split requires minting a new benchmark
id (`--new-benchmark-id F-v2`) written to its own directory.

No historical verdict file was rewritten.

## What the deterministic sidecars show

`w2r/sidecar_w1a/` and `w2r/sidecar_w1b/` re-run W1A and W1B under deterministic
folds, beside the frozen artifacts rather than over them.

**W1B — stable.** Verdict `BCFT_SIGNAL_PARTIAL` in both. The load-bearing
arm-separated conclusions are unchanged: 2CK "BCFT_SELECTION significantly worse
than AFFINE_LIO" holds in 4 of 4 cells in both runs; 3CK "affine exponent
favoured" moves 11/12 → 12/12. 78 of 120 cells shift numerically (largest
0.013) and 14 change significance, all in cells already reported as
nuisance-dominated.

**W1A — the label is fold-sensitive, the conclusion is not.** The literal
verdict string moves `AFFINE_SIGNAL_MIXED` → `AFFINE_SIGNAL_POSITIVE`, purely
because the single adverse cell lost significance. The conclusion actually
reported — a **null for static k-only affine descriptors at matched capacity** —
is unchanged and in fact cleaner under deterministic folds:

| contrast | frozen | deterministic |
|---|---|---|
| vs `GLOBAL_SU2` | 1/8 significant | 0/8 |
| vs `AFFINE_WRONG_K` | 0/8 | 0/8 |
| vs `AFFINE_SCRAMBLED` | 1/8 | 0/8 |
| vs `GENERIC` (capacity contrast) | 4/8 favour affine | 1/8 |

Read the frozen W1A label as "MIXED-or-POSITIVE depending on fold draw"; the
matched-capacity null is the stable part.

**W2 — exactly invariant.** W2 constructs its own folds and was migrated to the
shared helper. Re-running the migrated code reproduces the frozen W2 artifact
bit-for-bit: 50 effect cells, maximum absolute difference 0.00e+00.
