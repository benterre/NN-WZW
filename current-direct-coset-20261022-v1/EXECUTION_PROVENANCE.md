# Execution provenance and scope refinements

The immutable physics/numerical sources are identified by
`protocol.json:current_numerical_source_hashes`. Their bytes were checked on
every command entry. The current normalizers, regulator implementations,
readouts, affine corrections and shared-frequency feature definitions were
not edited. Source-only Git attributes preserve those recorded bytes.

The gain adapter has SHA-256
`b646fc19769c667f6782a882fbdbeb9e3c8512a5a3bd5d9bc703845845f6214f`.
It retains species gain exponents through the current compiler. Its analytic
theta derivatives, finite means and conditional-pair collection are checked
against the unmodified current evaluators at nonzero gains. Full-regulator
comparison results are retained in
`results/pair_full_regulator_validation.json`.

The initial historical-position integration command completed 101 of 156
configurations before being interrupted to switch to the already validated
current conditional-pair backend. The resumed command completed the other
55. These are newly integrated current-law values, not historical arrays.
The fresh-position command completed all 156 configurations. Each uses two
radial orders and the frozen alpha vector appropriate to its bank. The TT
diagnostic independently completed all 240 profile/pair configurations.
The half-epsilon ablation completed 312 additional configurations.

Some driver edits occurred while earlier commands were running. The stage
records retain starting and ending driver hashes and explicitly flag this;
Python workers continued executing the version they had loaded. These edits
added backend selection, checkpoints/provenance, missing-input handling,
supplementary scope, or serialization handling. They did not change the
frozen current numerical modules or operating points. Executed initial and
resumed driver versions are retained in `source_snapshots/`; additional
local snapshots remain under `source_initial/` and `stage_sources/`.

Three dense C excluded quartics exhausted bounded expanded/factorized
compilation attempts. Those are software/resource limits, not failed WZW
physics tests. Six common excluded patterns were completed at all three
profiles and both widths. W's remaining three quartics were additionally
completed at the predeclared representative R3 setting, giving all nine W
patterns there. Partial direct-only R1 exploratory files are retained but
are not used to claim completed validation outside that scope.

The first joint alpha-column diagnostic used a conservative full-column
finite-difference error in a joint SVD threshold. A large alpha column can
then obscure otherwise resolved gain modes. The refinement keeps the gain
range fixed, uses the frozen five-point Richardson stencil, compares the
projected step/order changes, and separately gives base/appended SVD ranks at
the same joint threshold. Normalizing a column for the quotient-range test
does not alter the declared alpha metric. The executed first refinement is
retained as a source snapshot; a small finalizer adds the consistent-scale
SVD audit. No direction or target was optimized to force a rank result.

Width-coefficient resolution was refined to compare each degree with its
own order24/order40 difference. Exact feature-index polynomial coefficients
were used rather than fitting archived arrays. Finer perturbations of the
same frozen extra C direction check the local linear regime and rounding
floor; the direction, metric and target are unchanged.

The initial sampling command computed its first cell but failed to export
a NumPy long-double target to JSON. The serializer was repaired and resume
now requires a complete data-and-summary checkpoint. The incomplete cell
was recomputed with the unchanged seeds, settings and readout. This was an
export failure, not a physics failure or a successful sampling gate.

The sampling comparison distinguishes literal networks, amplitude-only
conditional integration, radius-conditional integration, a fixed scalar
control variate with residual radial Monte Carlo, and deterministic
population integration. Radius conditioning uses the existing current pair
compiler and retains the complete same-neuron diagonal. Its preflight gates
production against the independent full-current compiler. Its validation
uses new seeds, while the original physical settings and accuracy gates
remain fixed. Estimator development/validation is separate from the fresh
worker production timing measurements.

New alpha comparisons use only the frozen union of user-requested baseline
points and compatible imported TT selections. No new epsilon optimization,
exhaustive heatmap, rank/level sweep, charged sewing, O9, transfer or depth
campaign is performed. TT validation points and higher-point validation
positions/components are not used to retune anything.

Datasets and caches remain local. The public source/configuration/report
commit is intentionally separate from unrelated pre-existing working-tree
changes. Historical artifacts are evidence, not numerical acceptance
criteria or substitutes for these new executions.
