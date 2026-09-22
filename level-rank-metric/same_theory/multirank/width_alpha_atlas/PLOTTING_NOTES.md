# Plot construction and visual checks

Each heatmap uses the saved 301 by 301 array directly: 301 distinct alpha values and 301 distinct positive integer widths. The widths include 1, 262144, every intervening power of two, and additional integer values. No coefficient, width column, or image pixel is used to invent a newly evaluated grid point.

The horizontal coordinate is log2(width), with tick labels showing the actual integer widths. Cells extend halfway to neighbouring coordinate centres in this logarithmic coordinate. The displayed domain begins and ends at the evaluated endpoint centres. Every heatmap axis is physically square: comparison panels measure approximately 5.4812 by 5.4812 inches; standalone panels measure 5.4912 by 5.4912 inches. Colorbars lie outside those squares. Exported PNG pages use 240 DPI. The page also contains titles, legends and captions, so the complete page need not be square.

The heatmap uses a 256-color discrete palette. Adjacent horizontal cells receiving exactly the same palette colour are combined into one vector rectangle. This reduces PDF size without changing any cell value or display colour; it does not interpolate the numerical data. The PDF heatmap cells, axes, contours and text are vector objects. Matplotlib embeds the narrow colorbar as a small raster strip (the independently inspected comparison contains a 25 by 548 pixel strip); the whole PDF should therefore not be described as wholly free of raster objects. The 1100-pixel gallery previews are reduced copies of the high-resolution PNG figures, never an alternative numerical grid.

Colour limits are the rounded full minimum and maximum of resolved log10(error) values within each comparable family. Direct and parent figures share limits. Individual complex magnitudes and sector realified RMS values form separate scale groups. Core selected-bank aggregates and Cartan-only aggregates also form separate groups. No percentile truncation or numerical floor is substituted into the logarithm.

Exact algebraic zeros are white, values at or below the declared numerical integration indicator are grey, and failed integrations are magenta. Bias-dominance figures distinguish direct-only zero, parent-only zero, both-zero, unresolved and failed cases; they never introduce an epsilon denominator. A both-zero ratio is undefined. The integration indicator comes from coefficient refinement plus a floating summation estimate; it is not a rigorously enclosed integration error.

The white curve identifies the restricted-grid minimizing alpha for the displayed observable. Gold boundaries enclose the complete, possibly disconnected set satisfying the 5 percent criterion plus the numerical indicators at the candidate and selected minimum. Flatness means numerical indistinguishability across the whole alpha domain, not simply belonging to the 5 percent band. Exact-zero maps do not select an arbitrary alpha. Boundary and unresolved minima have distinct marks. The current complete input catalogue contains resolved and exact-zero minimum categories; the remaining cases are exercised by tests. Fixed error contours are drawn only when 0.01, 0.001 or 0.0001 occurs within the resolved error range.

Individual labels retain the actual generator names supplied by the numerical manifest. Configuration coordinates and generator definitions are in the accompanying convention and data documents. Parent labels mean the physical SU(N) level k sector inside SU(Nk) level 1 / SU(k) level N, with baseline coset stress. The k=1 controls display the trivial denominator explicitly. The comparison is at equal width per pool, not equal computational cost.

## Executable commands

Run from the repository root with its existing CPU virtual environment. The command creates one Progress Relay session in the parent process; worker processes render independent maps and never create sessions. Completed worker results are observed before their counts advance.

```powershell
.venv/Scripts/python.exe level-rank-metric/same_theory/multirank/width_alpha_atlas/plot_atlas.py --input level-rank-metric/same_theory/multirank/width_alpha_atlas/data --output level-rank-metric/same_theory/multirank/width_alpha_atlas/rendered --workers 8 --dpi 240 --resume
```

Omit `--resume` and use a new output directory for a fresh reproduction. To regenerate one map in a new directory, add `--map N3_k4_HEF_config1`. `--formats comparison` restricts the exported layouts when desired. Resuming requires identical source, input manifest, DPI, selected output layouts and colour limits. Changing the number of CPU workers does not change the plotting protocol.

```powershell
.venv/Scripts/python.exe -m pytest level-rank-metric/same_theory/multirank/width_alpha_atlas/test_plot_atlas.py test_direct_wzw_progress.py -q
```

The nine plotting tests and eleven existing offline progress lifecycle tests passed. The actual one-map 301 by 301 smoke run connected to Progress Relay and confirmed bounded terminal flush. During the full run, four workers were deliberately stopped and the 62-map checkpoint resumed with eight workers; the interruption is recorded in `rendered/run_history/` and was not marked a successfully completed relay session. Final run connectivity and shutdown are recorded in `rendered/plots.json`. Viewer display has not been independently confirmed.

## Visual inspection

The inspected comparisons cover JJ at (4,2), mixed JJJ at (3,4), JJJJ at (2,5), connected JJJJ at (5,2), TT at (4,3), and TJJ at (2,4), plus an exact-zero Cartan three-current identity control. Axes, square areas, integer ticks, colour scales, theory names, component names, contours, minima, masks and legends were checked. A suspected truncation of the mixed-JJJ preview was resolved by inspecting original-resolution crops: its title contains “SU(3) at level 4”, and the parent y-axis ticks show complete values “2.0”, “1.5”, and “1.0”. The original figure required no change. Inspection crops are retained in `visual_checks/`.

A compound-vector-path optimization and vertical rectangle merging were investigated without changing the production renderer. The former reduced one PDF size but ran more slowly (12.87 seconds versus 12.14 seconds in the concurrent benchmark); the latter removed too few polygons to justify a restart. The original cell renderer was retained. These measurements describe that rendering workload, not network-computation performance.
