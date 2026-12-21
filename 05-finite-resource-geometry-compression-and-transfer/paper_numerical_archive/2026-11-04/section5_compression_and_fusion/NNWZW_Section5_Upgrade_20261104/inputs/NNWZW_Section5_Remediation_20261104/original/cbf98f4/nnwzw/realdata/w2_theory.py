"""W2 theory certificate: SU(3)_2 channel-anisotropy scaling.

Committed BEFORE any W2 target is inspected.  Every exponent is derived from
boundary CFT and verified against the certified machinery; none is fitted to,
or checked against, the Fig. 6 conductances.

Embedding
---------
The three-channel Kondo fixed point is described by the Affleck-Ludwig
conformal embedding

    SU(2)_3^{spin}  x  SU(3)_2^{channel}  x  U(1)^{charge}                (W1)

Both non-abelian factors are certified in this repository: SU(2)_3 and SU(3)_2
are two of the eight theories in the frozen suite, and they are in fact one of
the four certified level-rank pairs, SU(2)_3 <-> SU(3)_2.

Channel anisotropy
------------------
Opening QPC2 away from the symmetric setting breaks channel symmetry, so the
driving operator lives in the **channel** factor SU(3)_2, not in the spin
factor.  It is the adjoint primary of SU(3)_2, Dynkin labels (1,1), which lies
in the level-2 integrable alcove.  Its dimension follows from Sugawara,

    h_adj = C_2(adj) / (2 (k + N)) = 6 / (2 (2 + 3)) = 3/5               (W2)

(verified: quadratic_casimir((1,1), 3) = 6 and conformal_weight((1,1), 3, 2)
= 3/5 from the frozen certified feature module).  The operator is relevant, and
its RG eigenvalue is

    y_channel = 1 - h_adj = 2/5                                          (W3)

so a detuning ``delta_tau`` of scaling dimension ``y_channel`` produces the
scaling variable

    u_channel = delta_tau * T^{-2/5}                                     (W4)

up to one non-universal multiplicative conversion between small ``delta_tau``
and the bare boundary coupling.  That single constant is absorbed by the
downstream linear model; no other map from tau is fitted.

Wrong-sector control
--------------------
If one mistakenly used the **spin** sector's j = 1 dimension for a channel
perturbation,

    h_spin = j(j+1)/(k+2) = 2/5   at j = 1, k = 3                        (W5)
    y_wrong = 1 - h_spin = 3/5
    u_wrong = delta_tau * T^{-3/5}                                       (W6)

(verified: conformal_weight((2,), 2, 3) = 2/5).  This is a physically wrong but
dimensionally identical control: same functional family, same capacity, wrong
WZW factor.

References
----------
* I. Affleck, A. W. W. Ludwig, Nucl. Phys. B 360, 641 (1991) -- embedding (W1)
  and the boundary operator content of the overscreened fixed point.
* I. Affleck, A. W. W. Ludwig, Phys. Rev. B 48, 7297 (1993) -- boundary
  perturbation theory and RG eigenvalues.
* A. W. W. Ludwig, I. Affleck, Nucl. Phys. B 428, 545 (1994) -- channel
  anisotropy as the leading relevant channel-sector perturbation.
* Z. Iftikhar et al., Science 360, 1315 (2018) -- the Fig. 6 measurements only.

Nothing from NRG, from the published T_K or T_co, from fitted exponents, or from
fixed-point classifications enters any W2 training feature.
"""
from __future__ import annotations

from fractions import Fraction

SPIN_FACTOR, CHANNEL_FACTOR = ("SU(2)_3", "SU(3)_2")

#: certified Sugawara weights, cross-checked against the frozen feature module
H_CHANNEL_ADJOINT = Fraction(3, 5)     # SU(3)_2 adjoint (1,1)
H_SPIN_J1 = Fraction(2, 5)             # SU(2)_3 j = 1

Y_CHANNEL = 1 - H_CHANNEL_ADJOINT      # 2/5  -- correct
Y_WRONG_SECTOR = 1 - H_SPIN_J1         # 3/5  -- physically wrong sector

#: Frozen scaling coordinate per representation: u = delta_tau * t^(-y),
#: with t = T / T_ref.  GENERIC uses y = 0 (no scaling at all);
#: GLOBAL_SYMMETRY uses the marginal / logarithmic form a finite symmetry with
#: no anomalous dimension would give; EXPONENT_SCRAMBLED flips the sign of the
#: correct exponent, matching its magnitude while destroying the RG structure.
SCALING_SPEC = {
    "GENERIC": dict(kind="power", y=Fraction(0), note="raw detuning, no scaling"),
    "GLOBAL_SYMMETRY": dict(kind="log", y=None,
                            note="marginal running delta_tau * log(1/t); finite "
                                 "SU(2)xSU(3) structure carries no anomalous "
                                 "dimension"),
    "CHANNEL_WZW_CORRECT": dict(kind="power", y=Y_CHANNEL,
                                note="equation (W4), SU(3)_2 channel adjoint"),
    "SPIN_WZW_WRONG_SECTOR": dict(kind="power", y=Y_WRONG_SECTOR,
                                  note="equation (W6), SU(2)_3 spin j=1"),
    "EXPONENT_SCRAMBLED": dict(kind="power", y=-Y_CHANNEL,
                               note="sign-flipped correct exponent; same "
                                    "magnitude, destroyed RG structure"),
    "LEARNED_EXPONENT": dict(kind="power", y=None,
                             note="y selected from training configurations only "
                                  "over a frozen grid"),
}
LEARNED_Y_GRID = [Fraction(i, 10) for i in range(1, 11)]

REPRESENTATIONS = list(SCALING_SPEC)


def verify_against_certified_machinery() -> dict:
    """Re-derive both weights with the frozen certified feature module."""
    from ..interface.level_rank_features import conformal_weight, quadratic_casimir
    h_adj = conformal_weight((1, 1), 3, 2)
    h_spin = conformal_weight((2,), 2, 3)
    return dict(
        channel_adjoint_casimir=str(quadratic_casimir((1, 1), 3)),
        channel_adjoint_h=str(h_adj), matches_W2=h_adj == H_CHANNEL_ADJOINT,
        spin_j1_h=str(h_spin), matches_W5=h_spin == H_SPIN_J1)


def certificate() -> dict:
    return dict(
        gate="W2-T0", frozen_before_touching_W2_targets=True,
        embedding="SU(2)_3^spin x SU(3)_2^channel x U(1)^charge",
        both_factors_certified=True,
        factors_are_a_certified_level_rank_pair=True,
        equations={
            "(W2) h_adj": "C_2(adj)/(2(k+N)) = 6/10 = 3/5",
            "(W3) y_channel": "1 - h_adj = 2/5",
            "(W4) u_channel": "delta_tau * T^{-2/5}",
            "(W5) h_spin(j=1)": "j(j+1)/(k+2) = 2/5",
            "(W6) u_wrong_sector": "delta_tau * T^{-3/5}"},
        y_channel=str(Y_CHANNEL), y_wrong_sector=str(Y_WRONG_SECTOR),
        scaling_spec={k: {kk: str(vv) for kk, vv in v.items()}
                      for k, v in SCALING_SPEC.items()},
        learned_exponent_grid=[str(y) for y in LEARNED_Y_GRID],
        verification=verify_against_certified_machinery(),
        forbidden_inputs=["NRG curves or labels", "published T_K", "published T_co",
                          "published fitted exponents", "fixed-point classifications",
                          "any low-temperature target-derived scale"],
        references=[
            "Affleck & Ludwig, Nucl. Phys. B 360, 641 (1991)",
            "Affleck & Ludwig, Phys. Rev. B 48, 7297 (1993)",
            "Ludwig & Affleck, Nucl. Phys. B 428, 545 (1994)",
            "Iftikhar et al., Science 360, 1315 (2018) -- measurements only"],
        only_nonuniversal_freedom=("a single multiplicative conversion between "
                                   "small delta_tau and the boundary coupling, "
                                   "absorbed by the downstream linear model"))
