# Shared numerical methods

`engine/` contains the finite-field recipes, exact moment compilers, binary64 native graph evaluator, radial integration and figure helpers. `wakimoto/` contains the exact affine and normal-ordering formulae used by the compiler. `current/` contains the gain and covariance calculations used by the calibration and timing experiments.

`inputs/disk-design.json` fixes the seeded ordered position banks. `inputs/position-hashes.json` verifies the 64 fitting pairs and 16 reserved pairs after regeneration. The [Section 4 drivers](../) write compiled graphs, quadrature caches and plots in their replay output directories.
