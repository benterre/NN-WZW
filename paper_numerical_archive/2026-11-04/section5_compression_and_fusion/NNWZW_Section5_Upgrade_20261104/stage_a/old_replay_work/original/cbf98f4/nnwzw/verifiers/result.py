"""Common result type shared by every verifier gate (kinematic, algebraic,
modular, categorical, bridge).

The Architecture First discipline this engine implements requires that a
candidate level-rank correspondence which passes an earlier gate (e.g.
kinematic) never be silently treated as evidence for a later, independent
gate (e.g. categorical).  ``VerifierResult`` is the uniform unit each gate
emits so a composite audit can report every layer explicitly rather than
collapsing them into one boolean.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Literal

Layer = Literal["kinematic", "algebraic", "modular", "categorical", "bridge"]


@dataclass(frozen=True)
class VerifierResult:
    name: str
    layer: Layer
    passed: bool
    status: str
    inputs: dict[str, Any] = field(default_factory=dict)
    observables: dict[str, Any] = field(default_factory=dict)
    expected: dict[str, Any] = field(default_factory=dict)
    residuals: dict[str, Any] = field(default_factory=dict)
    tolerances: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    provenance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class GateSummary:
    """Pass/fail rollup for one gate layer, as a row in a summary table."""

    layer: Layer
    passed: bool
    n_results: int

    @staticmethod
    def from_results(layer: Layer, results: list[VerifierResult]) -> "GateSummary":
        relevant = [r for r in results if r.layer == layer]
        return GateSummary(layer=layer, passed=all(r.passed for r in relevant) if relevant else False,
                            n_results=len(relevant))


@dataclass(frozen=True)
class LevelRankVerification:
    """Composite audit across all gates for one level-rank correspondence.

    ``results`` preserves every individual :class:`VerifierResult` so that a
    pass at one layer is never conflated with a pass at another.  ``passed``
    is true only if every requested, non-optional layer passed.
    """

    family: str
    label: str
    results: list[VerifierResult]
    raw_audit: Any
    passed: bool

    def by_layer(self, layer: Layer) -> list[VerifierResult]:
        return [r for r in self.results if r.layer == layer]

    def gate_table(self) -> dict[Layer, bool]:
        table: dict[Layer, bool] = {}
        for layer in ("kinematic", "algebraic", "modular", "categorical", "bridge"):
            relevant = self.by_layer(layer)  # type: ignore[arg-type]
            if relevant:
                table[layer] = all(r.passed for r in relevant)  # type: ignore[index]
        return table

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "label": self.label,
            "passed": self.passed,
            "gate_table": self.gate_table(),
            "results": [r.to_dict() for r in self.results],
        }
