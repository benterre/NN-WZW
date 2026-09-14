# WZW operator rebuild — specification

**Question.** Can the WZW architecture be reconstructed as a positive-Hilbert-space
operator-valued neural field, with the network supplying a one-particle feature
architecture and CAR/fermionic second quantization supplying the chiral quantum
statistics?

Four notions are kept strictly apart throughout:

1. classical positive stochastic process — **falsified in P0**, not revisited;
2. operator-valued chiral field — built here;
3. positive Hilbert/Fock-space state — built and verified here;
4. classical probability distribution — only after choosing measurements.

(2) and (3) are never called a positive stochastic process.

## Gates

* **R1** free-fermion CAR baseline: derive the colour-current OPE by fermionic
  Wick contraction, tracking every sign. The result must be *derived*, not
  inserted and then fitted.
* **R2** the same `NK`-fermion Fock space must carry `su(N)_K`, `su(K)_N` and a
  `u(1)`, with the two SU algebras mutually commuting and the central-charge
  identity `c_{N,K} + c_{K,N} + 1 = NK`.
* **R3/R4** honest CAR lift of the *existing* neural feature layer; an explicit
  statement of what the network contributes, and a vacuity check.
* **R5** branching inside the common Fock space, tracking Young diagrams,
  transposition, U(1) charge, fermion number and simple-current orbits.
* **R6** first non-trivial conformal-block transport.

## Hard stops

Failure of free fermions to reproduce the algebra; failure of colour/flavour to
commute; failure of the embedding identity; the existing features not forming a
valid one-particle CAR architecture; a mathematically vacuous neural
contribution; branching failure once U(1) and simple currents are included; a
degenerate block pairing. Conventions are never changed after inspecting a result.
