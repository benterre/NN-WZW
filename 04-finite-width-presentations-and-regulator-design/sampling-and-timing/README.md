# Sampling uncertainty and evaluation costs

Figure 3 uses R3, the Table 1 damping, zero spectral exponent, canonical gains and 4,096 independent estimates. The left panel compares continuum discrepancy and sampling uncertainty from integrated moments at 255 widths. The right panel and Table 13 compare the full calculation, gain-dependent repeated evaluations and fixed-parameter repeated evaluations. Each presentation runs three single-thread repetitions at widths 1, 1,000 and 1,000,000.

Choose a fresh sibling copy and run the timing calculation when other scientific workloads are idle.

```powershell
$s = '04-finite-width-presentations-and-regulator-design'
$sample = "$s/replay-sampling"
Copy-Item -LiteralPath "$s/sampling-and-timing" -Destination $sample -Recurse
& $py "$sample/sampling.py" --smoke
& $py "$sample/run.py" --fresh
```

`sampling.csv` records the mean, bias and uncertainty terms. `timing_workers.csv`, `timing_summary.csv` and `timing_ratios.csv` supply Table 13 and the right panel. `reference/` records the original absolute times and ratios. Fresh times depend on the hardware and its load. Run without `--fresh` to resume an interrupted timing schedule.
