"""Gate T0: frozen BCFT theory map for the charge-Kondo low-T exponents.

Derived from boundary conformal field theory alone and committed BEFORE any
experimental target is touched.  No exponent here is inferred from, fitted to,
or checked against the measured conductances.

Derivation
----------
Affleck and Ludwig solve the overscreened k-channel Kondo problem as a boundary
CFT.  In the conformal embedding

    su(2)_k  x  su(k)_2  x  u(1)                                            (1)

the spin sector is the su(2)_k WZW model.  Its integrable primaries carry

    h_j = j(j+1) / (k + 2),        j = 0, 1/2, ..., k/2                     (2)

which is exactly the conformal-weight spectrum certified for SU(2)_2 and
SU(2)_3 in gate W0A.  The overscreened fixed point is reached by fusion with
the spin-1/2 primary, and the leading irrelevant boundary operator is the
first current descendant of the spin-1 (adjoint) primary,

    O_irr = J_{-1} . Phi_{j=1},                                            (3)

whose boundary scaling dimension is

    Delta_irr = 1 + h_{j=1} = 1 + 2/(k + 2).                               (4)

Its coupling lambda has dimension 1 - Delta_irr = -2/(k+2), so first-order
boundary perturbation theory gives a leading finite-temperature correction

    delta O(T) / O  ~  lambda T^{Delta_irr - 1}  =  (T/T_K)^{2/(k+2)}.     (5)

Hence the first-order affine exponent

    alpha_k = Delta_irr - 1 = 2/(k + 2)                                    (6)
        k = 2 -> 1/2        k = 3 -> 2/5.

Observable selection rule
-------------------------
Equation (6) is the exponent of the *operator*, not automatically of any given
observable.  Whether the first-order term appears in a particular quantity is
fixed by the matrix element of O_irr between the boundary states that the
observable connects.  For the charge-Kondo conductance the two-channel case is
special: the first-order contribution to the conductance vanishes, and the
leading non-vanishing correction is second order in lambda,

    alpha_2^{cond} = 2 * (2/(k+2))|_{k=2} = 2 * (1/2) = 1,                 (7)

i.e. a linear-in-T approach to the fixed-point conductance.  For k = 3 no such
cancellation occurs and the first-order term survives,

    alpha_3^{cond} = 2/5.                                                  (8)

Equations (7)-(8) are the BCFT_SELECTION map; equation (6) alone is AFFINE_LIO.

Source basis
------------
* I. Affleck, A. W. W. Ludwig, "Critical theory of overscreened Kondo fixed
  points", Nucl. Phys. B 360, 641 (1991) -- embedding (1), spectrum (2),
  identification (3) of the leading irrelevant operator and its dimension (4).
* I. Affleck, A. W. W. Ludwig, "Exact conformal-field-theory results on the
  multichannel Kondo effect", Phys. Rev. B 48, 7297 (1993) -- finite-T
  boundary perturbation theory giving (5)-(6).
* A. W. W. Ludwig, I. Affleck, Nucl. Phys. B 428, 545 (1994) -- boundary
  operator content and which observables the leading operator contributes to.
* K. A. Matveev, Sov. Phys. JETP 72, 892 (1991); Phys. Rev. B 51, 1743 (1995)
  -- charge-Kondo mapping of a metallic island to the two-channel Kondo model.
* A. Furusaki, K. A. Matveev, Phys. Rev. B 52, 16676 (1995) -- conductance of
  the charge two-channel Kondo circuit and the cancellation behind (7).

The experimental paper (Iftikhar et al., Science 360, 1315 (2018)) supplies the
measurements only.  Its fitted exponents and its fitted T_K values are NOT used
here, by either this module or any W1B model.
"""
from __future__ import annotations

from fractions import Fraction

#: physical channel numbers present in Benchmark F
ARMS = {"2CK_SYMMETRIC_FIXEDPOINT_ARM": 2, "3CK_SYMMETRIC_FIXEDPOINT_ARM": 3}


def h_spin_one(k: int) -> Fraction:
    """h_{j=1} = 2/(k+2), equation (2) at j = 1."""
    return Fraction(2, k + 2)


def delta_irrelevant(k: int) -> Fraction:
    """Delta_irr = 1 + h_{j=1}, equation (4)."""
    return 1 + h_spin_one(k)


def affine_lio_exponent(k: int) -> Fraction:
    """alpha_k = Delta_irr - 1 = 2/(k+2), equation (6)."""
    return delta_irrelevant(k) - 1


def bcft_selection_exponent(k: int) -> Fraction:
    """Conductance exponent including the charge-Kondo selection rule.

    k = 2: first order vanishes, leading correction is second order, eq. (7).
    k = 3: first order survives, eq. (8).
    """
    a = affine_lio_exponent(k)
    return 2 * a if k == 2 else a


#: The frozen exponent map for every W1B model, by physical channel number.
#: WRONG_SELECTION misapplies the cancellation to the three-channel arm instead
#: of the two-channel one.  The mission's minimal suggestion -- naive 1/2 on the
#: 2CK arm with a correct 3CK arm -- is exactly AFFINE_LIO, so it cannot serve
#: as a separate control; that coincidence is recorded rather than hidden.
EXPONENT_MAP = {
    "AFFINE_LIO": {2: affine_lio_exponent(2), 3: affine_lio_exponent(3)},
    "BCFT_SELECTION": {2: bcft_selection_exponent(2), 3: bcft_selection_exponent(3)},
    "WRONG_SELECTION": {2: affine_lio_exponent(2), 3: 2 * affine_lio_exponent(3)},
    "WRONG_LEVEL": {2: bcft_selection_exponent(3), 3: bcft_selection_exponent(2)},
}

MINIMAL_WRONG_SELECTION_EQUALS_AFFINE_LIO = (
    EXPONENT_MAP["AFFINE_LIO"] == {2: Fraction(1, 2), 3: Fraction(2, 5)})


def certificate() -> dict:
    """Machine-readable form of the frozen theory map."""
    return dict(
        gate="T0",
        frozen_before_touching_experimental_targets=True,
        equations={
            "(2) h_j": "j(j+1)/(k+2)",
            "(4) Delta_irr": "1 + 2/(k+2)",
            "(6) alpha_k affine LIO": "2/(k+2)",
            "(7) alpha_2 conductance": "2 * 1/2 = 1 (first order vanishes)",
            "(8) alpha_3 conductance": "2/5 (first order survives)"},
        per_k={str(k): dict(h_spin_one=str(h_spin_one(k)),
                            delta_irr=str(delta_irrelevant(k)),
                            affine_lio_alpha=str(affine_lio_exponent(k)),
                            bcft_selection_alpha=str(bcft_selection_exponent(k)))
               for k in (2, 3)},
        exponent_map={m: {str(k): str(v) for k, v in d.items()}
                      for m, d in EXPONENT_MAP.items()},
        references=[
            "Affleck & Ludwig, Nucl. Phys. B 360, 641 (1991)",
            "Affleck & Ludwig, Phys. Rev. B 48, 7297 (1993)",
            "Ludwig & Affleck, Nucl. Phys. B 428, 545 (1994)",
            "Matveev, Sov. Phys. JETP 72, 892 (1991); Phys. Rev. B 51, 1743 (1995)",
            "Furusaki & Matveev, Phys. Rev. B 52, 16676 (1995)"],
        no_experimental_input=dict(
            fitted_T_K_used=False, fitted_alpha_used=False,
            exponents_derived_from="boundary CFT only",
            experimental_paper_supplies="measurements only"),
        notes=dict(
            minimal_wrong_selection_equals_affine_lio=
            MINIMAL_WRONG_SELECTION_EQUALS_AFFINE_LIO,
            wrong_selection_defined_as=
            "cancellation misapplied to the 3CK arm (alpha_3 = 4/5) with the "
            "naive first-order 1/2 retained on the 2CK arm",
            consistency_with_W0A=
            "h_j used here is the certified SU(2)_k conformal-weight spectrum"),
    )
