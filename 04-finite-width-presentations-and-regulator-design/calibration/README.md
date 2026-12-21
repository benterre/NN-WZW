# Calibration over 255 widths

Figure 2 and Tables 8–12 use the 255 distinct integers obtained by rounding 301 logarithmically spaced widths from 1 to 1,000,000. Tables 8–10 define the correlators, position banks and complex scaling factors. The bounded optimizer sees 40 fitting coordinates. It starts from zero gains at each width and presentation. The 64 held and 104 fresh-position coordinates supply separate error measurements.

From the repository root, prepare a fresh sibling copy. `reference/` preserves the published settings and fit results.

```powershell
$s = '04-finite-width-presentations-and-regulator-design'
$cal = "$s/replay-calibration"
Copy-Item -LiteralPath "$s/calibration" -Destination $cal -Recurse
& $py "$cal/run_grid.py" smoke
& $py "$cal/run_grid.py" integrals --workers 4
& $py "$cal/run_grid.py" check-cache
& $py "$cal/run_grid.py" fit
& $py "$cal/verify_results.py"
& $py "$cal/summarize.py"
& $py "$cal/plot_grid.py" --legend-right
```

Compare the fitted, held and fresh-position RMS metrics in `RESULTS.json` with `reference/published-fits.json`. The verification script recalculates all 3,060 RMS endpoints and 1,530 ratios from the fit residuals. `APPENDIX_TABLES.tex` and `figures/calibration_ratios.pdf` are generated after the fit.
