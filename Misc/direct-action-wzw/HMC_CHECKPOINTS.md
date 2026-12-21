# HMC checkpoints and deterministic continuation

The command-line sampler now writes an initial checkpoint, a checkpoint every 128 completed trajectories, and a final checkpoint before saving the full observables. The interval can be set with --checkpoint-every. The default device remains CPU.

A checkpoint contains the current weights, force and energy, per-chain random-generator states, adapted step sizes, warmup acceptance window, production acceptance counts, iteration, archived NN features, retained weights and proposal energy errors. It omits the much larger retained current and field arrays. On resume those observables are reconstructed from the retained weights without drawing random numbers.

The file is written to a temporary path, flushed, and atomically replaces checkpoint.npz. A failed write leaves the preceding complete checkpoint intact. An interruption inside a trajectory returns to the last complete checkpoint; work since that checkpoint is repeated with the saved random state.

Start a new run as before, using a new output directory. To continue an interrupted run:

```powershell
python direct_wzw_su2.py --output PATH_TO_RUN --resume
```

Unspecified arguments are restored from the original protocol. Explicitly different model or sampler arguments are rejected. The saved protocol is not rewritten. Completed runs with samples.npz are preserved rather than resumed.

Continuation also refuses mismatched source files, configuration, protocol, runtime versions or Torch thread count. If the working implementation has since changed, use the source archived with that run, under the recorded runtime:

```powershell
python PATH_TO_RUN/source/direct_wzw_su2.py --output PATH_TO_RUN --resume
```

Both checkpoint.npz and protocol.json are required. The source subdirectory is checked against the original hashes. A run started before checkpoint support was added cannot be resumed by this mechanism; no checkpoint state can be reconstructed from a progress message alone.

The direct Python hmc interface accepts checkpoint_path, checkpoint_every, resume and protocol keyword arguments. Its old arguments remain supported. Direct callers should pass their frozen protocol and retain the corresponding source snapshot.

## Audit

The deterministic test interrupts an actual two-chain SU(2) run during warmup adaptation, resumes it, interrupts again after some retained observations, and resumes to completion. Every returned sample array, derived observable, acceptance rate and final step size is exactly equal to an uninterrupted run. The test also changes the newly reconstructed feature basis before resume and verifies that the archived basis is restored.

Separate tests reject configuration, source and protocol tampering; verify that a failed atomic write preserves the previous file; and exercise the command-line restoration of nondefault frozen arguments. The existing independent one-interior-vertex HMC-versus-quadrature test passes after the sampler changes.

```powershell
python -m unittest test_direct_wzw_checkpoints -v
```

The checkpoint work leaves the field, action and force kernels unchanged. At the main task's request, the Config and command-line defaults for triangle quadrature were separately changed from order three to order five. Order three failed the declared quadrature tolerances in the tested level-32 example. Order five remains subject to convergence checks, particularly at lower levels. It is not a guarantee of continuum or quadrature accuracy.

Jobs already running when checkpoint support was added kept their loaded implementation and archived sources. Those five production ensembles have now completed. Their lack of checkpoint support during sampling remains recorded; completed arrays are preserved.
