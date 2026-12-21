# Higher stress-tensor moments

This collection extends the calculation to selected four- and five-stress insertion configurations. It contains tests of streamed, packed and checkpointed contractions. The local campaign holds expensive checkpoints, numerical comparisons and resource measurements.

The lower-order derivation and shared evaluator are in [Section 4](../../04-finite-width-presentations-and-regulator-design/). Include its `stress` directory and the repository root in `PYTHONPATH` before running `stress_highpoints.py --help` or the reference controls. Some original scripts assume the directory layout of the original campaign. The checkpoints remain local while their dependencies are audited.
