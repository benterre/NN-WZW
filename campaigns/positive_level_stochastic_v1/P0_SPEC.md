# P0 — Specification

**Objective.** (P0A) Can the certified positive-level affine current algebra be
represented by a positive commuting stochastic field in the bilinear/Gaussian
architecture class? (P0B) If so, what fixes its probability law beyond the
holomorphic moments?

A null/no-go is a successful outcome. No ML claim is made in this campaign.

## A0 — Frozen convention

Hermitian generators `tr(T^a T^b) = delta^ab/2`, `[T^a,T^b] = i f^abc T^c`.
Target OPE, signs **read from the certification source**, not from documentation:

    J^a(z) J^b(w) ~ sigma_k K delta^ab/2 /(z-w)^2 + sigma_f i f^abc J^c(w)/(z-w)

Recorded in `CERTIFIED_OPE_CONVENTION.json` together with the file sha256 and the
exact lines that set each sign.

## A1–A5

A1 derive `E[J J]`, `E[J conj(J)]` and the connected cubic tensor for the AG6
sampler, analytically and by Monte Carlo. A2 the general commuting-field
obstruction, with every hypothesis stated and positivity used only if genuinely
needed. A3 an exhaustive table of candidate convention repairs; a repair counts
only if it maps the **whole** affine algebra to the frozen convention, not merely
the central term. A4 the enlarged Gaussian class, gated by A2. A5 identifies
which assumption must be abandoned (Grassmann / signed measure / non-Gaussian
positive), without conflating an algebraic representation with a probability law.

## B1–B4

B1 the similarity non-identifiability theorem; B2 its reinterpretation as a
positive Hermitian metric `G`; B3 physically motivated `*`-constraints reduced to
finite matrix equations `B^dagger G = w G B`; B4 nested-probe Kolmogorov
consistency.

## P0C

Exactly one status is frozen from `PHYSICAL_ML_PRIOR_CERTIFIED`,
`AUXILIARY_STOCHASTIC_MODEL_ONLY`,
`NO_POSITIVE_STOCHASTIC_COMPLETION_IN_TESTED_CLASS`,
`STOCHASTIC_COMPLETION_UNRESOLVED`.
