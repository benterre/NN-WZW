Final closure update / correction on Hardy criticality
One correction to our previous handoff: the canonical Hardy point is not stationary only because of flavour symmetry, and the earlier \(2.3\times10^{-33}\) autograd number should not be used as evidence. That number came from a superseded readout whose normalization became singular on exactly-null Hardy descendant words.
We rederived the result using exact Grassmannian curves and a complete tangent-coordinate scan.
The actual symmetry is the one-particle grading \(U(1)_h\), with
$$ [h,A_p^g]=-pA_p^g. $$
The sewn loss is \(U(1)_h\)-invariant. At a graded Hardy projector its gradient must lie in the weight-zero tangent sector. If all retained grading shells are complete, that sector is pure gauge, so physical stationarity follows analytically.
The resulting classification is:
$$ \begin{array}{c|c} SU(2)_3\ (6,6) & \text{strict local minimum}\\ SU(2)_3\ (8,6) & \text{saddle}\\ SU(3)_2\ (6,6) & \text{strict local minimum}\\ SU(3)_2\ (8,6) & \text{saddle}. \end{array} $$
At the complete-shell points every one of the 432 coordinate directions has positive curvature. At the partial-shell points additional physical weight-zero directions become available; \(SU(2)_3(8,6)\) has 13 negative coordinate directions and \(SU(3)_2(8,6)\) has one. This explains why adaptive compression helps at asymmetric ranks despite the Hardy point itself remaining numerically critical.
The appropriate verdict is therefore
HARDY_CRITICALITY_PROVED_MECHANISM_PARTIAL:
stationarity is proved at complete shells from grading symmetry, while the extra cancellation of first derivatives at partial shells remains numerically observed rather than analytically explained.
We have also packaged scripts/reproduce_affine_sewing.py. It independently reruns, from the library only and without training or rewriting frozen artifacts, the five affine-sewing gates that were unavailable when your 10b5034 report was produced:
AFFINE_CHANNEL_EXPONENTS_CERTIFIED,
AFFINE_SEWN_SU2_3_BLOCK_CERTIFIED,
AFFINE_SEWN_SU3_2_BLOCK_CERTIFIED,
AFFINE_SEWN_LEVEL_RANK_BLOCK_CERTIFIED,
and MONODROMY_HARDENED.
Our own reproduction passes all five, but we are explicitly not calling that independent verification; your reproduction remains marked pending.
The Phase 2 interpretation itself is unchanged:
finite compression preserves CAR exactly but destroys the affine algebra, adaptive Grassmannian subspaces can improve charged-block approximation when truncation exposes suitable directions, and the tested O9 parameterization provides no advantage over direct Grassmann optimization.