"""Family-specific level-rank mapping backends.

Each module ports one pre-discovery verifier from
``nnwzw_experiments/architecture_duality_discovery_seed_v2`` with its exact
arithmetic unchanged, and adds a ``to_verifier_results`` adapter that exposes
the ported audit as :class:`~nnwzw.verifiers.result.VerifierResult` objects
tagged with the correct evidence layer.

- ``c_type``: (C_n)_k <-> (C_k)_n, vacuum-normalized complement correction.
- ``b_odd``: (B_n)_{2k+1} <-> (B_k)_{2n+1}, orthonormal (sqrt) orbit sums.
- ``bd_resolved``: (B_k)_{2n} <-> (D_n)_{2k+1}, resolved D packets.
- ``bd_neural_bridge``: optional highest-weight neural primary bridge for
  the resolved B/D correspondence (layer="bridge", never part of the
  algebraic/modular/categorical proof itself).
"""
