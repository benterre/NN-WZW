# Fresh R3 alpha-zero sampling and timings

REPORT.md is the self-contained report intended for copying back into ChatGPT.
It uses only this run's newly computed numerical results.

One-command CPU reproduction from the repository root:

```powershell
.\.venv\Scripts\python.exe sampling-timing-alpha0-20261109-v1/run.py --fresh
```

Without `--fresh`, existing timing-worker records are resumed. The fresh option
backs up the preceding aggregate/labels in ignored build/ and reruns all eighteen
workers sequentially. It does not remove previous campaigns. Each new worker
starts with fresh process-local models, programs and numerical coefficient
caches. Sampling finishes before timing; plotting starts after all workers exit.

Separate entry points used for the executed calculation:

```powershell
.\.venv\Scripts\python.exe sampling-timing-alpha0-20261109-v1/sampling.py --smoke
.\.venv\Scripts\python.exe sampling-timing-alpha0-20261109-v1/sampling.py
.\.venv\Scripts\python.exe sampling-timing-alpha0-20261109-v1/timing.py --limit 1
.\.venv\Scripts\python.exe sampling-timing-alpha0-20261109-v1/timing.py
.\.venv\Scripts\python.exe sampling-timing-alpha0-20261109-v1/export_results.py
```

The first limited worker is a fully specified production measurement used to
verify the actual driver; the following command resumes the remaining seventeen.
No favorable restart or timing selection is used. Source/settings and hardware
are retained in PROTOCOL.json, SOURCE_MANIFEST.json and ENVIRONMENT.json.

All progress-reporting commands use the local installed Progress Relay wheel
through the existing project helper, one reporter at command entry. Child
timing workers have no network reporting. The parent owns progress, observes
worker exceptions and keeps its reporting context alive until children exit.
Credentials are read from the existing process environment; ordinary relay
outages are nonfatal. No credentials are stored. The current numerical engine
is imported without changes. No GPU is used or probed.

`N_samp=4096` is the independent-estimate budget in the integrated finite-width
SE/RMSE calculation. It is not a claim to have drawn 4096 complete networks at
each of255 widths. The data include population means, full2x2 real/imaginary
estimator covariances, bias, SE and total RMSE for all three estimators. Moment
integration resolution/seed diagnostics are separate. The sampling figure uses
the residual-radial estimator whose scalar contribution is averaged exactly.

No manuscript/LaTeX file is generated, built or edited. Protected source hashes
are checked after the calculation. Final figures are standalone assets in this
directory; existing manuscript figure assets remain untouched.

After rendering and visually inspecting both PDF panels:

```powershell
.\.venv\Scripts\python.exe sampling-timing-alpha0-20261109-v1/finalize.py --visual-reviewed
& .\sampling-timing-alpha0-20261109-v1/cleanup.ps1
.\.venv\Scripts\python.exe -B sampling-timing-alpha0-20261109-v1/finalize.py --visual-reviewed
```

The cleanup removes only disposable worker status files and Python bytecode.
The full CSV/JSON findings requested in this task are retained. No numerical
arrays, neuron streams or compiled/integration caches are committed.
