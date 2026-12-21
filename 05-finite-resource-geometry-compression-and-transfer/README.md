# 5. Finite-resource geometry, compression and transfer

The three experiments keep different resources fixed. Section 5.1 compares retained fermionic modes, §5.2 holds out whole fusion-label groups, and §5.3 holds out charged preparations and insertion geometries. Equations, figures and tables refer to [arXiv:2611.21503v1](https://arxiv.org/abs/2611.21503v1).

The [November 4 numerical release](paper_numerical_archive/2026-11-04/) came from `6fd89fe` on `codex/same-theory-wakimoto`. It contains the original frozen inputs, run records, failed cases, model states and scored predictions. The public copy uses relative paths in source and provenance. Its four updated release manifests cover 9,716 files. The independent archive check also verifies 33 recovery files. Work in copies so that the release manifests remain valid.

## §5.1 Compression of charged blocks

Table 2 compares fixed Hardy windows, random projections and adaptive frames at the retained-mode conditions of §5.1. Use the five starts from protocol S5-C2. Adaptive selection uses the source training and validation nodes. The last arm uses all nodes and serves as the evaluation-informed proxy. The physical comparison to KZ is in Table 14. The archived scoring output records quotient-to-KZ and compressed-to-quotient errors separately.

The [precursor](compression-precursor/) preserves the integration branch's earlier protocol. For SU(2)₃ at (10,6), it gives a Hardy error of 0.5114256. The Appendix E protocol gives 0.3871486, which rounds to 0.3871 in Table 2.

## §5.2 Fusion-label transfer

Table 3 uses the orbit-averaged fusion multiplicity of (5.6). The three- and five-orbit directions contain 27 and 125 ordered entries. The splits hold out unordered-multiset groups. Calibration queries and all source checkpoints are in the S5-T2 release. The deterministic check reconstructs the tensors via the Verlinde formula and verifies the transposition correspondence entry by entry.

```powershell
& $py 05-finite-resource-geometry-compression-and-transfer/verify_fusion_inputs.py --output tmp/fusion-labels.json
```

The three-orbit tensor has 13 zeros and 14 ones. The five-orbit tensor has 72 zeros, 52 ones and one two. The published transfer gate fails under the declared information regime. The corresponding direct and stronger algebraic baselines are retained.

### Replay Tables 2, 3 and 14

Set up a separate CPU Python 3.11 environment for this release. The original build used macOS and Torch 2.0.0.post101. The Windows replay used NumPy 1.25.2, SciPy 1.11.4 and Torch 2.0.0+cpu.

```powershell
$root = (Get-Location).Path
$s = Join-Path $root '05-finite-resource-geometry-compression-and-transfer'
$arc = Join-Path $s 'paper_numerical_archive/2026-11-04'
$tools = Join-Path $s 'portable-replay'
py -3.11 -m venv tmp/section5-venv
$archivePy = (Resolve-Path tmp/section5-venv/Scripts/python.exe).Path
& $archivePy -m pip install numpy==1.25.2 scipy==1.11.4 matplotlib==3.10.9 psutil rich
& $archivePy -m pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cpu
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
& $archivePy -X utf8 "$arc/verify_recovery.py"
& $archivePy -X utf8 "$arc/recovery_audit/verify_saved_compression_arrays.py"
```

Replay all 105 saved compression cases and 300 saved transfer jobs. Preparation sets the compression replay's projection to the archived invariant basis. The independent Gram and coefficient comparison then applies the projection used for the saved predictions. The Windows startup path supplies the standard-library ZIP codec before the transfer worker's label-isolation check and supplies the process resource API used by the archived Python code. The Linux or macOS commands in the original campaign guide use their standard resource module.

```powershell
$saved = Join-Path $root 'tmp/section5-saved/upgrade'
& $archivePy -X utf8 "$tools/prepare.py" appendix-e $saved
$env:PYTHONPATH = Join-Path $tools 'appendix_e_windows'
Push-Location $saved
& $archivePy -X utf8 src/replay.py compression
& $archivePy -X utf8 src/replay.py transfer
Pop-Location
```

For fresh training, use a new destination. Both completion seals must exist before scoring. Compare `scoring/compression_summary.json`, `scoring/compression_cells.json` and `scoring/transfer_summary.json` to the archived scores and the unrounded table records. The original [campaign guide](paper_numerical_archive/2026-11-04/section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104/START_HERE.md) specifies the splits, query order and cost accounting.

```powershell
$fresh = Join-Path $root 'tmp/section5-fresh/upgrade'
& $archivePy -X utf8 "$tools/prepare.py" appendix-e $fresh --fresh
Push-Location $fresh
& $archivePy -X utf8 -u src/run_confirmatory.py transfer
& $archivePy -X utf8 -u src/run_confirmatory.py compression
& $archivePy -X utf8 src/query_broker.py
& $archivePy -X utf8 src/score_transfer.py
& $archivePy -X utf8 src/score_compression.py
Pop-Location
```

The fresh Windows run matches every displayed value in Tables 2 and 14 and the original compression and transfer gate outcomes. The three-orbit Blind MAE in Table 3 is 0.6643 on this run and 0.6640 in the paper. The other eleven entries match at printed precision.

## §5.3 Charged-channel couplings

The two response matrices and continuum pairing in (5.11) carry source-only fits to target predictions. Table 4 uses grades two through four at 34 cross ratios. Table 5 and Figure 4 compare predictions from frozen fits with finite-neural and KZ targets. Table 6 uses new nonlinear charged preparations in the noiseless and one-percent instrument-noise settings. Figure 7 follows all twenty grade-three width and regulator cells per side.

The charged release uses two adjacent sibling releases. The saved verifier rebuilds public KZ transports, charged CAR states, finite-width moments and the selected-state predictions. The portable command determines the change of public KZ basis from two transport endpoints and validates it on the held-out cross ratios. It also projects independently rebuilt grade-three contractions to the saved frame. Both operations use public invariant data.

```powershell
$env:PYTHONPATH = $root
# On Windows with Git for Windows, find GNU patch from the Git installation on PATH.
$gitCmd = (Get-Command git.exe).Source
$gitBin = Join-Path (Split-Path (Split-Path $gitCmd)) "usr/bin"
$env:PATH = $gitBin + ";" + $env:PATH
$charged = Join-Path $root 'tmp/section5-saved/charged'
& $archivePy -X utf8 "$tools/prepare.py" charged-response $charged
$crown = Join-Path $charged 'section5_crown_20261104'
& $archivePy -X utf8 "$tools/charged_response.py" $crown --output tmp/section5-crown-check.json
```

The fresh replay below recomputes the grade-three regulator and width sweep and the joint grade-two through grade-four cell in Table 4. It applies the original source fits to all held-out cells for Table 5. It trains the 40 selected source and direct-target neural models for Table 6 using `PURE_ENSEMBLE_DESIGNS.npz`, with each source fit chosen by source validation. The original plotter uses the stored physical grade convergence series and the newly generated response and score records.

```powershell
$chargedFresh = Join-Path $root 'tmp/section5-fresh/charged'
& $archivePy -X utf8 "$tools/prepare.py" charged-response $chargedFresh --fresh
Push-Location (Join-Path $chargedFresh 'section5_crown_20261104')
& $archivePy -X utf8 continuum/grade3_refined.py
& $archivePy -X utf8 continuum/grade4_precision_cell.py
& $archivePy -X utf8 learning/no_refit_grade3.py
& $archivePy -X utf8 learning/no_refit_grade4.py
& $archivePy -X utf8 learning/pure_learning.py pure_probe/mean_frozen/PURE_ENSEMBLE_DESIGNS.npz
& $archivePy -X utf8 figures/make_crown_figure.py
Pop-Location
```

Use `continuum/GRADE4_RESULTS.json` for Table 4, `learning/NO_REFIT_RESULTS.json` for Table 5, and `learning/pure/RESULTS.json` for Table 6. The plotter writes the grade convergence, regulator ladder and prepared-state comparison in a single PNG and SVG. The v1 source uses three restyled PDFs. The [figure crosswalk](paper_numerical_archive/2026-11-04/published_figures/) gives the panel mapping and the exact arXiv PDFs.
