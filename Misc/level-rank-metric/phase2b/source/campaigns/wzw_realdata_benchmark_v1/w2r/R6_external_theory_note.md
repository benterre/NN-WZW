# R6 — external theory comparison (interpretation only)

Written after R0–R5 were frozen. **No external curve, `T_K`, `T_co`, fitted
exponent or crossover value was used as a training input at any point in W2 or
W2R** — the audit in `w2r_results.json` records `forbidden_inputs_used` all
false, and this note changes no number.

## Published NRG flow (Iftikhar et al. 2018 supplementary)

The original analysis computes the universal charge-Kondo conductance flow by
NRG and compares it against the predicted fixed points `G_2CK = e²/h` and
`G_3CK = 2 sin²(π/5) e²/h`. Two points bear on what W2/W2R found:

* The paper states the 3CK approach law as `ΔG ∝ T^{2/5}` and notes explicitly
  that a contemporaneous preprint (Bao 2017) derives `T^{4/5}` instead, i.e. the
  exponent was not settled even in the source. Our R(y) profile puts the
  empirical minimum at **y ≈ 0.30–0.35** with 0.40 inside the bootstrap CI and
  0.80 far outside it. That is consistent with the `2/5` branch and
  inconsistent with `4/5`, which is a mild independent discrimination between
  two published alternatives — obtained without using either as an input.
* The NRG flow is computed in the scaling limit `k_B T_K / D → 0`. Our warm
  training window (18–75 mK) is not obviously inside that limit, which is the
  same window concern T1 raised for the 2CK arm.

## 2026 FRG work on the high-transparency 3CK device

Treated as an external qualitative benchmark only. The relevant contact point is
that a functional-RG description of the same high-transparency regime predicts
crossover behaviour away from the symmetric point rather than a single power
law. Our far-band results are the empirical counterpart: `R(y)` there is
**monotonically increasing from `y = 0`**, so no channel scaling coordinate helps
at all, and `CHANNEL_WZW_CORRECT` is significantly *worse* than `GENERIC`
(+0.029). A single critical scaling variable is the wrong description far from
the manifold, which is what a crossover treatment would say.

## What this comparison does and does not license

It supports reading the W2 result as *local* — the frozen verdict
`CHANNEL_WZW_SIGNAL_LOCAL` — and it is consistent with the `2/5` branch of the
literature. It does **not** license any claim that the learned model reproduces
NRG or FRG, nor any claim about device-independent generality: per R5 these are
210 tunings of one physical device.
