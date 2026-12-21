# AG6 consistency review

The [report](REPORT.md) gives the mathematical and numerical derivations. The [collaborator summary](COLLABORATOR_SUMMARY.md) follows the results and corrections. The [working note](working_note.tex) contains the three-page LaTeX summary.

The review evaluates the finite Gaussian current representation, including its higher moments, geometry and auxiliary learning tasks. Section 12 of the report specifies the metrics, dependencies and reproduction commands. The conclusions are limited to the finite construction studied there.

`verify_ag6.py` needs the original input ZIP and its manifest. Restore both from commit `d4541ac` from the repository root. The command reads the original Git blobs as bytes, so the archive hash can be checked before extraction.

```powershell
$ag6 = 'Misc/level-rank-metric'
& $py -c 'import pathlib, subprocess, sys; folder=pathlib.Path(sys.argv[1]); files=("NN-WZW-integration-pre-discovery-levelrank-verifiers.zip", "ag6_review/archive_manifest.json"); [(folder/f).write_bytes(subprocess.check_output(["git", "show", "d4541ac:level-rank-metric/"+f])) for f in files if not (folder/f).exists()]' $ag6
& $py "$ag6/ag6_review/verify_ag6.py" --help
```

The ZIP and manifest are local dependencies. The verifier checks the recorded archive hash and extracts its files under `source/`. Use new output directories for numerical replays.
