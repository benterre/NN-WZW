# Current and stress derivative plots

Open the [same HTML gallery](../index.html#derivative-correlators) for 288 new direct/parent comparisons across 29 pairs. Every individual panel has **301×301 evaluated cells**, using 301 distinct integer widths and 301 independently integrated alpha values.

- [Scientific report, numerical results and reproduction commands](REPORT.md)
- [Collaborator summary](COLLABORATOR_SUMMARY.md)
- [Derivative formulas and independent checks](DERIVATION.md)
- [Canonical stress extension for all 29 pairs](stress_work/README.md)
- [Complete array verification](verification_arrays/results.json)
- [Exact current scaling and alpha minima](current_scaling/results.json)

All 29 pairs include first- and second-derivative Cartan-current and stress two-point functions. The 14 original core/control pairs also include root-current derivatives. Two position configurations are included for each observable. The finite law and physical scales are stated in [PROTOCOL.json](PROTOCOL.json). All calculations use CPU.

These arrays are finite neural ensemble **mean biases** against the matching finite-regulator Gaussian reference; they do not measure sampling uncertainty or learning cost. Every inverse-width term is retained. The numerical floors are empirical quadrature/summation indicators.

Extract the separate `derivative_data_*` and `derivative_figures_*` ZIP downloads beside the atlas `index.html`; their entries already contain the `derivatives/` prefix. The combined gallery ZIP embeds all 1,085 old and new comparison previews and includes source, protocols, coefficients, verification results and selected full-resolution figures. Reproduction requires the matching project checkout and existing virtual environment.
