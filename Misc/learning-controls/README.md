# Learning and compression controls

These scripts test finite-probe covariance compression, stress statistics and level–rank kernel transfer. Their observables and train/test designs differ from the polarized mode and charged-response experiments in §5. Each script's report lists its dataset construction and outcomes.

```powershell
& $py Misc/learning-controls/nn_wzw_ml_compression.py --help
& $py Misc/learning-controls/nn_wzw_level_rank_learning.py --help
```

The prototype and local diagnostics are retained for follow-up work. See the frozen protocols needed for the published results in [Section 5](../../05-finite-resource-geometry-compression-and-transfer/).
