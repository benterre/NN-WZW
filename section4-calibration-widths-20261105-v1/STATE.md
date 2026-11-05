# Completed width extension — 2026-11-05

Executed fourteen new canonical-start fits: W/C at L=1,10,100,1000,10000,
100000,1000000. The frozen R3 alpha=0 law, masks, RMS/loss denominators,
bounds, penalty, step cap, gradient stopping rule and 24-iteration budget
are unchanged. Every run starts separately at theta=0.

All new F/H/V aggregate RMS values decrease, with nonmonotone width ratios.
W reaches the original gradient tolerance after 7/5 steps at 100000/1000000;
the other twelve new fits use the full 24-step budget. At 1000000 final
validation RMS is 2.10865325 W / 2.45236125 C, despite C's stronger reduction
relative to its own starting error. The old C4096 deterioration remains.

The logarithmic-width plot retains the seven new points plus the earlier
256/4096 fits, explicitly labelled reused. The original L256 spectrum PDF
is byte-identical. The current manuscript has the section inline; the
primary table and discussion and both uses of the shared plot were updated.
Earlier pasted versions, duplicate-label warnings and unrelated material
are preserved. The full 112-page manuscript builds with no new warning sets
and was reviewed at print size, including table/footer clearance.

Verified 84 new residual endpoint norms and 42 ratios, plus 24 old endpoint
norms at the saved gains without repeating those optimizations. New ratio
sensitivity to radial order 24/40 is at most 1.701e-10. Original evaluator,
compiler and optimizer source hashes match. Live relay connection, lifecycle,
failure/cancellation and bounded shutdown passed; viewer display unconfirmed.

Temporary numerical arrays, traces and compiled/integration caches are
deleted after QA under the standing storage instruction. Full-precision
compact findings, final gains, frozen protocol, source, figures, source
patch and verification/deletion records are retained. No job remains running.
This concerns the scoped reference-neural construction; no separate
direct-action research milestone or universal optimization claim follows.
