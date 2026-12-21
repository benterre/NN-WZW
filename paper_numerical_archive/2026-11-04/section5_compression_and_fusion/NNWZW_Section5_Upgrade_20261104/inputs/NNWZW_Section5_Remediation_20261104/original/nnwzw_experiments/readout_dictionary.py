"""Typed local readout dictionaries for architecture-first WZW tests."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PrimitiveFeature:
    feature_name: str
    weight: int
    charge: int | None
    parity: str
    derivative_order: int
    primitive_type: str


@dataclass(frozen=True)
class WickMonomial:
    monomial_id: str
    expression: str
    weight: int
    normal_ordered: bool
    uses_derivative: bool
    factors: tuple[str, ...]


SU2_PRIMITIVES = (
    PrimitiveFeature("beta", 1, None, "bosonic", 0, "beta_gamma"),
    PrimitiveFeature("gamma", 0, None, "bosonic", 0, "beta_gamma"),
    PrimitiveFeature("dphi", 1, None, "bosonic", 1, "cartan_boson"),
    PrimitiveFeature("dgamma", 1, None, "bosonic", 1, "beta_gamma"),
)


def su2_primitive_table() -> list[PrimitiveFeature]:
    return list(SU2_PRIMITIVES)


def enumerate_su2_weight_one_dictionary(max_gamma_power: int = 2) -> list[WickMonomial]:
    """Enumerate a minimal local Wick dictionary of target conformal weight 1."""

    out: list[WickMonomial] = []

    def add(monomial_id: str, expression: str, factors: tuple[str, ...], normal_ordered: bool, uses_derivative: bool) -> None:
        out.append(WickMonomial(monomial_id, expression, 1, normal_ordered, uses_derivative, factors))

    add("beta", "beta", ("beta",), False, False)
    for power in range(1, max_gamma_power + 1):
        gamma_part = "gamma" if power == 1 else f"gamma^{power}"
        add(
            f"gamma{power}_beta",
            f":{gamma_part} beta:",
            tuple(["gamma"] * power + ["beta"]),
            True,
            False,
        )
    add("dphi", "dphi", ("dphi",), False, True)
    add("gamma_dphi", ":gamma dphi:", ("gamma", "dphi"), True, True)
    add("dgamma", "dgamma", ("dgamma",), False, True)

    return out


EXPECTED_SU2_WAKIMOTO_SUPPORT = {
    "beta",
    ":gamma beta:",
    "dphi",
    ":gamma^2 beta:",
    ":gamma dphi:",
    "dgamma",
}


WRONG_WEIGHT_CONTROLS = {
    "gamma": 0,
    ":beta beta:": 2,
    ":dphi dphi:": 2,
    ":gamma dgamma beta:": 2,
}
