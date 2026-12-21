# Stress correlators and regulator selection

Set the Section 4 path from the repository root.

```powershell
$s = '04-finite-width-presentations-and-regulator-design'
```

## Table 1 and Figure 1

Section 4.2 selects a Gaussian damping per regulator by minimizing the larger of the W and C complex relative RMS errors on 64 ordered disk pairs. Both presentations use the same radial annulus with endpoints 0.01 and 1000. The selection includes the zero-damping boundary. `reference/table1.json` records the verified optimum and errors.

Figure 1 evaluates §4.3 on 301 exponents in [−5, 5] and 301 integer widths ending at 2¹⁸. The six panels display the restricted interval [−1.5, 1.5], including the sampled minima and the region within five percent of the minimum.

```powershell
& $py "$s/stress/run_tt_gaussian_relative_table.py" --output tmp/table1 --workers 3
& $py "$s/stress/reproduce_finite_width_figures.py" --paper-tt --workers 4 --output tmp/figure1
```

## Figures 5 and 6

Figure 5 reuses the 64 ordered pairs and appends a third point with seed 2026102803. The TTT expectation uses the Table 1 damping and the 91 exponents in the published interval. R1 uses the original running reduction bound for its numerical sensitivity mask. The predecessor-wave list recovers the bound at entry to each readout. The compiled graph determines the order of its radial leaves. The native evaluator requires GCC and a platform where long double matches binary64. Completed position checkpoints can be reused in the same output directory.

Figure 6(a) uses the R1 maps from Figure 1. The SU(2)₄ and SU(3)₄ comparisons in (b,c) each select their own matched Gaussian damping.

```powershell
& $py "$s/stress/higher_correlators.py" --paper-ttt --workers 2 --output tmp/figure5
& $py "$s/stress/render_higher_correlators.py" --workers 4 --output tmp/figure5
& $py "$s/stress/reproduce_finite_width_figures.py" --appendix-tt --workers 4 --output tmp/figure6
```

The figures are in `figures/panels/`. Add `--smoke` to the render or two-point commands for a small CPU calculation. `coset_decomposition.py` checks the parent, denominator and cross terms before normal ordering and subtraction enter the finite-width moment. Run `coset_decomposition.py --stage gaussian --smoke --output tmp/coset-decomposition` for a small Gaussian comparison.
