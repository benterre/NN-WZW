# Integration-branch compression experiment

This directory preserves the Phase 2f driver and records from `cbf98f4a2f50329903e19b8ce0662120d00e0279`. The optimizer varies a polarized one-particle frame and reads the block from compressed descendant Gram and coupling data. The original results are in `level-rank-metric/phase2f_charged_training/training_summary.json`.

In a fresh copy, install CPU PyTorch, add the [affine reference](../../03-neural-readouts-fermionic-state-spaces-and-four-point-transport/) to `PYTHONPATH`, and copy its `campaigns/phase2_test1_common_observable_v1` directory into `campaigns/` here. Then run `scripts/run_phase2f_charged_training.py`. The driver writes to the same path as the saved study. See [Section 5](../) for the difference between these results and those in the paper.
