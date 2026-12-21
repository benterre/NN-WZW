# Learning from Duality in Neural Network Field Theories

This repository contains the numerical calculations for *Learning from Duality in Neural Network Field Theories* by Pietro Capuozzo, Brandon Robinson and Benjamin Suzzoni. Equation, figure and table numbers refer to [arXiv:2611.21503v1](https://arxiv.org/abs/2611.21503v1).

The bosonic calculations compare realizations of the same current algebra at fixed regulator and finite feature width. The fermionic calculations concern angular readouts, charged sectors and conformal-block transport. Feature width, retained fermionic modes and number of sampled observations are separate parameters throughout.

| Paper | Directory |
| --- | --- |
| §2, Appendix A and Appendix D | [Neural architectures and affine current algebras](02-neural-architectures-and-affine-current-algebras/) |
| §3 and Appendix F | [Neural readouts, fermionic state spaces and four-point transport](03-neural-readouts-fermionic-state-spaces-and-four-point-transport/) |
| §4 and Appendices B and C | [Finite-width presentations and regulator design](04-finite-width-presentations-and-regulator-design/) |
| §5 and Appendices E and F | [Finite-resource geometry, compression and transfer](05-finite-resource-geometry-compression-and-transfer/) |
| Additional studies | [Misc](Misc/) |

Sections 1 and 6 discuss the construction and its implications. Each calculation is documented in the section where it is defined. See the [repository audit](Misc/REPOSITORY_AUDIT.md) for the reproduction record. The original §5 and Appendix E campaigns are in the [Section 5 numerical archive](05-finite-resource-geometry-compression-and-transfer/paper_numerical_archive/).

## Running the calculations

Run these PowerShell commands from the repository root. Python 3.12 was used for the CPU replay.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYTHONPATH = (Get-Location).Path
$env:MPLBACKEND = "Agg"
```


The commands display local progress with Rich. Use a fresh output directory for a new run. Some campaign drivers expect input and output files beside the script. Their READMEs give commands for running a separate copy.

## Citation

```bibtex
@misc{capuozzo2026learning,
  author        = {Capuozzo, Pietro and Robinson, Brandon and Suzzoni, Benjamin},
  title         = {Learning from Duality in Neural Network Field Theories},
  year          = {2026},
  eprint        = {2611.21503},
  archivePrefix = {arXiv},
  primaryClass  = {hep-th},
  doi           = {10.48550/arXiv.2611.21503}
}
```
