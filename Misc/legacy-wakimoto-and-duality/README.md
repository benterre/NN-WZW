# Legacy Wakimoto and level–rank work

`Wakimoto.py` is the original prototype. `Wakimoto_claude.py` is the earlier Monte Carlo and conditional Wick implementation described in the [original README](README-original.md). Its older ghost normalization differs from the real-oriented mixed contraction produced by (2.15)–(2.19). The historical central-charge calibration and notebook results belong to that setup. The current paper correlators use the [asymmetric feature law and moment backend in §4](../../04-finite-width-presentations-and-regulator-design/).

`level_rank.py` retains the exact integrable-weight, modular, fusion and KZ controls. `candidate_duality.py` and `structural_validator.py` explore candidate matches. `nn_wzw_global.py` contains the plane and torus controls. Run the standalone modules from this directory so sibling imports resolve. The original notebook requires Jupyter. The neural cutoff prototype requires its historical PyTorch environment.
