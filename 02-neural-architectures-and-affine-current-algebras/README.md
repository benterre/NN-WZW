# §2 Neural architectures and affine current algebras

## §2.1 Bosonic substrate and the Wakimoto construction

The regulated fields use common frequencies, common scalar phases and independent scalar amplitudes. Within a ghost pair the amplitudes are shared. The minus sign in the beta readout and the asymmetric normalization constants give the mixed contraction in (2.19). Reversing the field order changes the sign in the continuum contractions of (2.21).

The sign audit checks the regulated scalar and ghost contractions in (2.9)–(2.21), the current algebra and the stress normalization. [features.py](features.py) evaluates the regulated feature kernels, [exact.py](exact.py) supplies the independent continuum checks, and [audit.py](audit.py) runs the CPU calculation. The production implementation is the [polynomial compiler and radial evaluator](../04-finite-width-presentations-and-regulator-design/methods/) used in §4. The compiler implements the Appendix A recursion and affine normal products. It uses internal ghost coordinates with both fields negated, as documented in `models.py`.

```powershell
& $py -m pip install pytest
& $py -m pytest 02-neural-architectures-and-affine-current-algebras/test_audit.py -q --import-mode=importlib
```

See [the replay guide](REPRODUCING.md) for the audit command and saved outputs. The older `Wakimoto_claude.py` uses a different feature law. Its historical formulas and outputs are documented in [Misc](../Misc/legacy-wakimoto-and-duality/).

## §2.2 Fermionic substrate, CAR and the level–rank embedding

The row and column affine currents act in the same fermion parent. The [CAR reference](../03-neural-readouts-fermionic-state-spaces-and-four-point-transport/nnwzw/operator/) supplies the operator checks used by the affine-sewing verifier. The finite-width Fourier–Berezin moments of Appendix D and charged angular response of Appendix F require the sampling and readout records discussed in [Section 5](../05-finite-resource-geometry-compression-and-transfer/).
