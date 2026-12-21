# §3 Neural readouts, fermionic state spaces and four-point transport

## §3.1 Angular readouts

The angular Fourier coefficients in (3.1)–(3.7) become normalized half-integer modes. Their limiting anticommutator is (3.8). The [charged-response release](../05-finite-resource-geometry-compression-and-transfer/paper_numerical_archive/2026-11-04/charged_response/section5_crown_20261104/) implements the finite-window Bessel moments in `continuum/angular_moment_provider.py`. The validator compares two quadrature orders with independent scalar integrals and checks the finite-sample second-moment identity. Run it in a disposable charged-response copy prepared as described in [Section 5](../05-finite-resource-geometry-compression-and-transfer/).

```powershell
& $archivePy -X utf8 "$crown/continuum/angular_moment_provider.py"
```

## §§3.2–3.3 Charged channels and sewing

The charge-two decomposition and projectors are in (3.11)–(3.14). `nnwzw/operator/branching.py`, `nnwzw/affine/skew_howe.py` and the local wedge tests check this channel construction. The exact CAR and Fock implementations in `nnwzw/operator/car.py` and `nnwzw/affine/fock.py` supply the finite-grade inner products. `nnwzw/affine/module.py` and `nnwzw/affine/sewing.py` construct the Gram quotient (3.23), the Ward covectors (3.25) and the coefficients in (3.27).

## §3.4 Four-point transport

The independent KZ calculation in `nnwzw/blocks/kz.py` uses the representations in (3.29) and the connection in (3.30). `nnwzw/blocks/transport.py` solves for the horizontal pairing. `nnwzw/affine/monodromy.py` compares analytic intertwining and transport around the singular points. The tests compare residue spectra, series residuals, the pairing nullspace and its invariant singular values.

The implementation and frozen records come from `cbf98f4a2f50329903e19b8ce0662120d00e0279`. The residue spectra at cross ratio zero are `(-3/10, 1/10)` and `(-4/15, 2/15)`. The saved sewing records are under `level-rank-metric/phase2e_affine_sewing`. The final finite-feature and pure-probe calculations of Appendix F use the same public channel data and are reproduced by the [Section 5 commands](../05-finite-resource-geometry-compression-and-transfer/).

```powershell
$a = '03-neural-readouts-fermionic-state-spaces-and-four-point-transport'
$env:PYTHONPATH = (Resolve-Path $a).Path
& $py -m pip install pytest
& $py "$a/scripts/reproduce_affine_sewing.py" --compare --json tmp/affine-sewing.json
& $py -m pytest "$a/tests/test_phase2e_affine_sewing.py" -q -k 'not upstream_artifacts and not untouched' -p no:cacheprovider
$env:PYTHONPATH = (Get-Location).Path
```

The driver computes the five verdicts for the channel exponents, the two sewn blocks, the level–rank pairing and the monodromy intertwining. `AFFINE_SEWING_REPRODUCTION.json` records the original branch run. The pairing regression checks rank, singular values, dimension of the solution space and freshly computed horizontality residuals. These quantities are independent of the orthonormal bases chosen by the eigensolver. The two excluded integrity checks require additional Phase 2 files from the original integration branch.
