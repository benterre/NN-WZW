# Completed R3, alpha=0 sampling and timing comparison

All 255 saved widths and three canonical Cartan estimators are recomputed:
1530 mean/covariance/bias/SE/RMSE rows at N_samp=4096. These use newly integrated
finite-width moments, not 4096 literal networks at every width. Full CSV/JSON
results and integration-resolution records are retained as requested.

All 18 fresh timing workers completed sequentially at L=1,1000,1000000,
three repetitions per W/C presentation. No sampling/plot computation ran
concurrently. The three named workloads preserve the established computation
and cache definitions. Their C/W median ratios span10.081--11.4329 for Full
calculation,72.1969--75.6082 for Changing parameters, and1.35834--1.96962 for
Fixed parameters. Observed ranges are retained; no confidence intervals or
time-to-successful-accuracy claims are made.

The residual-estimator full2x2 covariance identity C=81W is checked over all
widths to1.43e-15 relative Frobenius error. The finite-Gaussian bias floors are
0.00505194 W and0.334645 C in metric I_2/2. All601 protected LaTeX/bibliography
source hashes are unchanged. The final PDFs/PNGs were visually inspected;
source, settings, results and reproduction command are in this directory.

No manuscript, LaTeX, alpha/regulator search, continuum construction, geometry,
raw-network covariance or matched-precision sampled-runtime study was run.
The direct-action program's unresolved milestones remain unchanged.
