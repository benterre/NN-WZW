# Direct-action neural WZW

These scripts define group-valued fields and test whether their regulated ensemble reproduces the planar compact WZW model. The project includes geometric reweighting and Metropolis sampling, the Wess–Zumino phase, current normalization and Ward identities. Its production estimators use the direct action and independent normalization protocol. The paper's $W$ result uses a Wakimoto free-field readout.

Read [NN_WZW_DIRECT.md](NN_WZW_DIRECT.md) and [GEOMETRIC_ACTION_REPAIR.md](GEOMETRIC_ACTION_REPAIR.md) for the measures, controls and unresolved scientific tests. The labelled working report is under [paper_direct_working](paper_direct_working/). The local `output/` directory holds prior evidence and source snapshots.

Install CPU PyTorch in the virtual environment, keep the repository root in `PYTHONPATH` and run `nn_wzw_direct.py --help` or `direct_wzw_experiments.py --help` from this directory with the project interpreter. Use a fresh output path for each run.
