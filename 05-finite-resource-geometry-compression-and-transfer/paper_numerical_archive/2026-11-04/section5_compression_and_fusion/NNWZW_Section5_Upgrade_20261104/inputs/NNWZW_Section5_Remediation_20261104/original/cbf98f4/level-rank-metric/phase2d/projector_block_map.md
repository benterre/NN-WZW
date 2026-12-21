# C5 — The projector-to-charged-block map

**Certificate NOT issued.** `PROJECTOR_TO_CHARGED_BLOCK_MAP_DEFINED` is
**withheld**, because C3 did not close.

## What is built and verified

The exact finite-`L` wedge/determinant formula is implemented:

    F_P(x)_{ij} = sum_{terms} c_3 c_4 * det( <w_a , u_b> )_{6x6}

with `w_a` the charge-6 background covectors, and `u_b = P phi(z_b) (x) f_b` the
six inserted one-particle vectors (one at `z_1`, one at `z_2`, two at `z_3`, two
at `z_4`). Every entry is a CAR/Fock matrix element built only from `P`, fixed
evaluation vectors, fixed charged vertices, fixed branching tensors and the fixed
charge-sector bra. **There is no fitted output coefficient anywhere**, and no
`2x2` adapter is appended.

## What blocks the certificate

With the only SU(6)-covariant background available (C3), the determinant
factorises and `F_P(x) = s(x) C`. The map is therefore *defined* as a formula but
is **not** a map onto the certified charged block: it collapses the two channels.
Issuing `PROJECTOR_TO_CHARGED_BLOCK_MAP_DEFINED` would assert a physical readout
that provably cannot carry the block's channel structure.

## Consequences for the downstream gates

* **C6 canonical Hardy validation** — not run. The verdict would be
  `CHARGED_BLOCK_READOUT_FAIL` by construction, and running it would only restate
  the C3 finding. Training is forbidden unless C6 returns
  `CHARGED_BLOCK_READOUT_RECOVERS_KZ`; it cannot.
* **C7 duality** — not run; there is no certified physical readout to intertwine.
* **D (all three arms), E (cost accounting)** — **not run**. Training a readout
  that cannot represent the target would produce a meaningless number, and cost
  accounting for it would invite exactly the false compression claim the protocol
  warns against.
