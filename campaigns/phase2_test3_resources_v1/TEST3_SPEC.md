# Phase 2, Test Three — resources at fixed accuracy

Gated on O5. Equal-`2NK` CK budgets are **not** the primary physical resource
match after P0/R1; they may appear only as historical auxiliary comparisons.

Recorded per model: `NK`, active rank `m`, ambient rank `L`, trainable parameter
count, accessible Grassmannian tangent rank, peak memory, operation count, and
timings including reconstruction and transport. The Fock basis is never
enumerated; the executed algorithm is least-squares / SVD on the ambient
one-particle design matrix.

Accuracy thresholds `eps in {1e-2, 3e-3, 1e-3}` were frozen before any model or
resource evaluation. The independently estimated benchmark error (KZ residual
`<= 1.8e-07`) is far below `1e-3/10`, so no threshold is dropped. Meaningful cost
reduction is preregistered at `>= 20%`; cost-match tolerance `+/- 5%`.

Models: **A** fixed Hardy CAR (rank-`m` canonical truncation, non-neural
baseline); **B** learned CAR at the same rank; **C/D** smaller-rank controls
covered by the rank sweep; **E** transport strategy (direct on either side, or
compute on one side and transport).
