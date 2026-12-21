"""Pre-discovery level-rank verifier engine.

Layered evidence hierarchy: kinematic -> algebraic -> modular -> categorical
(-> optional bridge).  Passing an earlier gate is never treated as evidence
for a later one; see docs/LEVELRANK_VERIFIERS.md.
"""

from .result import GateSummary, LevelRankVerification, VerifierResult
from .levelrank import verify_level_rank_pair

__all__ = [
    "VerifierResult",
    "GateSummary",
    "LevelRankVerification",
    "verify_level_rank_pair",
]
