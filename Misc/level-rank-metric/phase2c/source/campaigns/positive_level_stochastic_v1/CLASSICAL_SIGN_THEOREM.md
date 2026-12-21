# The classical commuting-field sign theorem

**Verdict: `CLASSICAL_SIGN_NO_GO_PROVED`.**

## Frozen convention (A0)

Hermitian generators `tr(T^a T^b) = delta^ab/2`, `[T^a,T^b] = i f^abc T^c`.
Signs read from `experiments/run_sun_neural_affine_current_certification.py` (sha256 `5a9c3ce0559e5846...`):

    J^a(z) J^b(w) ~ sigma_k K delta^ab/2 / (z-w)^2 + sigma_f i f^abc J^c(w)/(z-w)

with **sigma_k = 1**, **sigma_f = 1**, propagator
`<psi_i(z) chi_j(w)> = delta_ij / (z - w)`.

## Theorem

Let `chi_i(z)`, `psi^j(z)` be commuting complex random fields and
`J_M(z) = : chi_i(z) M^i_j psi^j(z) :`. Let

    H(z,w) = E[psi^i(z) chi_j(w)] / delta^i_j .

Because the variables **commute**, `E[chi_j(w) psi^i(z)] = E[psi^i(z) chi_j(w)]`,
so the contraction of `psi(w)` with `chi(z)` is the *same function* evaluated at
swapped arguments, `H(w,z)` — not an independent kernel. Then

    simple pole:  H(z,w) J_MN(w) + H(w,z) J_NM(w)
    double pole:  K tr(MN) H(z,w) H(w,z)

Affine closure requires the simple pole to be the **commutator**, forcing
`H(w,z) = -H(z,w)`. Writing `H(z,w) = c/(z-w)`:

    sigma_f = c ,   sigma_k = -c^2 ,   hence   **sigma_k = -sigma_f^2** .

Therefore `sigma_k / sigma_f^2 = -1`, whereas the certified convention requires
`+1`. The ratio is invariant under `J -> lambda J` (which sends
`sigma_k -> lambda^2 sigma_k`, `sigma_f -> lambda sigma_f`), so no normalisation
choice repairs it. Taking `c = ±i` does flip `sigma_k` to `+1` but makes
`sigma_f` imaginary, which is the same obstruction in a different place.

## Hypotheses actually used

| hypothesis | used |
|---|---|
| commuting (not anticommuting) variables | **yes — this is what does the work** |
| bilinear current `chi M psi` | yes |
| single chiral cross-contraction with a first-order pole | yes |
| affine closure (commutator simple pole) | yes |
| positivity of the law | **no** |
| Gaussianity | **no** |
| locality / probe assumptions | **no** |

The obstruction is a **commutativity** obstruction, not a positivity obstruction.
Accordingly no search over positive non-Gaussian commuting laws is warranted.

## Why `psi-psi` and `chi-chi` contractions do not rescue it

`E[psi^i psi^j]` carries two fundamental colour indices. The number of
SU(N)-invariant tensors there is {'su(2)': 1, 'su(3)': 0, 'su(4)': 0, 'su(5)': 0, 'su(6)': 0}: zero for
`N >= 3`, so the contraction vanishes by colour invariance. For `N = 2` the
epsilon tensor exists, but a single psi-psi contraction leaves a chi(z)chi(w) bilinear, which is not a current, so the algebra fails to close on currents.

## What must be abandoned

Exactly one of: commutativity (→ Grassmann/fermionic auxiliaries), positivity of
the weight (→ signed/complex measures), or the bilinear-current form.
