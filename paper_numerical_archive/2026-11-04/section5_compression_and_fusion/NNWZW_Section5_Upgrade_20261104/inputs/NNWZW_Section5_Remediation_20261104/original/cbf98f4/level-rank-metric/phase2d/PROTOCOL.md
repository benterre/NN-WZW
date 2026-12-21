# Phase 2d protocol

Two goals, kept separate with different success criteria:

1. **close the remaining Phase 2 charged-block dependency** (Sections C–G);
2. **formally close the bounded higher-current gate** already executed in Phase 2c
   (Section B).

Frozen and not reopened: P0, R1–R5, Phase 2a/2b, the Phase 2c neutral O9 task, and
the existing higher-current calculations — except for bounded regression/closure
checks. The Phase 2c neutral optimum is **not** reused as a charged-block oracle.

Upstream inputs are treated as immutable and recorded by sha256 in
`UPSTREAM_HASHES.json` (phase2b: 130 files, phase2c: 122 files). Phase 2c records
`source_commit = 06aacac`, the Phase 2 Test One/Three commit.

Conventions fixed once, before any evaluation: spatial one-particle space `H_L`
with Hardy evaluation vectors `phi(z)_n = z^{-n-1}`; internal space
`E = C^6 = C^2 (x) C^3` with the SU(2) factor first; fermions created by
`c^dag(u)` on the empty reference state; radial ordering `|z_1| > |z_2| > ...`.
CAR is exact for every feature map, so the feature map controls only the
contraction.
