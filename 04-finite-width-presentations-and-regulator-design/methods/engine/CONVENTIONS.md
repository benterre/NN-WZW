# Reciprocal bosonic current sectors

The primary rows compare two realizations of a fixed physical target:

| Pair | Direct | Same-parent coset output | Denominator |
|---|---|---|---|
| P23 | A23: SU(2) at level 3 | B23: SU(2) currents embedded in SU(6) at level 1 | SU(3) at level 2 |
| P32 | A32: SU(3) at level 2 | B32: SU(3) currents embedded in that same SU(6) parent | SU(2) at level 3 |

The two rows have different physical current spaces and central charges. The
denominator name never labels the output current sector. The bosonic parent
contains five scalars and fifteen ghost pairs, with no extra U(1).

## Finite neural law

The user chose the current manuscript's asymmetric ghost normalization for all
four primary models. Write `L_alpha` for the normalized radial integral and
`m` for width. With unit independent Gaussian amplitudes, each ghost pair uses

```text
gamma = sqrt(L_alpha/m) sum q^(-alpha) sqrt(2W) [b cos(u)+i c sin(u)]
beta  = -i sqrt(L_alpha/m) sum q^(-alpha) sqrt(2W) [c cos(u)-i b sin(u)]
```

Each scalar uses `2 sqrt(L_alpha/m) sum q^(-alpha) a cos(u+eta)`.
Within each main realization all elementary fields share each frequency W and
all scalar components share eta. Amplitudes are independent across scalar
species and ghost pairs; beta and gamma of one pair share both b and c. For
variance sigma squared, divide every amplitude prefactor by sigma. The same
branch `sqrt(W)=sqrt(p) exp(i theta/2)`, theta in [0,2pi), is used throughout.

Historical independent-species arrays use symmetric ghost factors
`-exp(-i*pi/4) sqrt(L_alpha)` and independent spectral banks and scalar phases.
Those are separately labelled controls. Changing only the ghost phases while
holding readouts fixed changes finite SU(3) moments: see `math_audit.txt` and
`convention_checks.json`. Complex inverse rescaling is different from the
harmless simultaneous real sign flip of b,c.

The primary common-W law has one spectral pool. Per width the real random
parameter counts are 6 for A23, 11 for A32, and 38 for the common parent.
Historical independent species have 2, 5, and 20 pools and 8, 20, and 80 real
parameters respectively. Hyperparameters and fixed readout coefficients are
not counted as sampled parameters. Unequal-width sharing must be separately
declared before interpreting allocation data.

## Rational model representation

`models.build_models()` returns A23, B23, A32, B32. Current polynomials use
monomials `((kind, species, derivative),...)` with complex coefficient pairs
of `fractions.Fraction`. The scalar atom is
`xi_i=-i sqrt(lambda_i) partial(phi_i)`, with exact rational `lambda_i` saved
in `model['lambdas']`. The old recursive coordinates use `p=-beta,q=-gamma`.

`model['currents']` stores rational polynomials and `current_scales` their
external normalization. The latter equals one except for J8, whose rational
generator is `diag(1,1,-2)/2` and external scale is `1/sqrt(3)`. Multiply the
scales of every current insertion when evaluating moments. Stress has scale
one. No rounding-based pruning is used in model construction.

Both `model['parent']` entries refer to one cached object with complete current
matrix, free stress, exact denominator Sugawara polynomials, and lambdas. The
stress is always the full subtraction `T_parent-T_denominator` evaluated by
affine normal products, including regular Taylor terms. No continuum-null
identity shortens the finite readout. `export_models` saves every polynomial,
the pickle bundle, inventory, and canonical content hashes.

## Basis alignment and tensor order

Use the parent order `(1,1),(1,2),(1,3),(2,1),(2,2),(2,3)`. Direct physical
generators are `R_n t_standard R_n`, with R reversing basis order. The parent
uses `X=t tensor I3` and `Y=I2 tensor T` in precisely those same oriented
Pauli/Gell-Mann bases. Thus J1...J3 and J1...J8 match the draft's finite-chain
labels after the explicit species map below; no data fitting enters alignment.

The existing negative-top-right recursive source maps to the draft by

```text
s_bi = -i partial(phi_(n-i-1))
p_gij = -beta_(n-j,n-i)
q_gij = -gamma_(n-j,n-i)
X_recursive = R_n X_chain R_n
```

Every current and stress was checked for n=2,3,4,6 with maximum floating
coefficient discrepancy below 4.5e-16. The prompt's positive-top-right
recursion omits the two ghost minus signs. This is consistent with the
recursive construction in [de Boer–Feher, Section 5.3](https://arxiv.org/html/hep-th/9611083v2).

Historical B32 uses C3 tensor C2. Its perfect shuffle is
`P[3*a+i,2*i+a]=1`. Transporting the entire matrix as `P I P^T` preserves trace
observables exactly. Keeping the canonical finite Wakimoto matrix fixed while
permuting only its embedded generators defines a different finite readout.
The canonical new B32 stress has 829 rational monomials, compared with 441
in the historical orientation. This difference is retained and documented.

## Continuum references and the quotient

`continuum_checks.continuum_moment(model, labels, positions)` is an independent
benchmark evaluator. J labels use the saved physical generators; Eij means
`R E_ij R/sqrt(2)`. It uses affine Ward recursion for currents and standard
stress identities for TJ, TT, TJJ, TTT. `connected=True` specifies connected
four-current data. It must never be called by a finite neural forward estimator.

The field-based evaluator separately derives OPEs and stress contractions from
the actual polynomials. Complete two- and three-current tensors, selected
nontrivial fourths, SU(3) root cycles, fresh points, Gram forms, and focused
integrability nulls are saved separately from the independent reference arrays.
Changing one polynomial coefficient is required to change the field output.
Numerical OPE tests use a declared tolerance; rational readout construction does
not turn those tests into exact symbolic proofs.

[Ostrik–Sun, Theorem 4.1 and Corollary 4.2](https://arxiv.org/pdf/1208.5131)
give the simple integrable vacuum branching underlying the mutual commutants.
For this pair the parent restricts to vacuum tensor vacuum plus the SU(2)
spin-one module tensor the SU(3) adjoint module. The latter starts at weight
one and supplies 24 extra parent currents. Consequently the parent is an
extension of the tensor product. Nonnegative denominator-mode invariance,
including zero modes, selects the complementary simple vacuum current algebra.
An auxiliary zero norm or equality of central charges alone is not that proof.

## Verification commands

From the repository root:

```powershell
.\.venv\Scripts\python.exe width-alpha-analysis\reciprocal-coset-analysis\check_conventions.py
.\.venv\Scripts\python.exe width-alpha-analysis\reciprocal-coset-analysis\check_su3_control.py
.\.venv\Scripts\python.exe width-alpha-analysis\reciprocal-coset-analysis\continuum_checks.py --output width-alpha-analysis\reciprocal-coset-analysis\results\continuum_v1
```

Use a fresh output directory for a changed protocol. `--smoke` restricts the
expensive tensor/Gram checks to direct models and samples four parent OPEs.
Progress is displayed locally with Rich.
CPU only; no accelerator detection or initialization occurs.
