# SU(N)_K neural primary/readout certification

This audit certifies primary/readout modules for the certified neural
affine currents `J_M = sum_copy :chi M psi:`. Each integrable highest
weight is realized as an irreducible submodule generated inside a tensor
product of exterior-column readouts.

All tested primary sectors certified: **YES**.

| theory | weights | max current-primary | max conformal h | simple-current | transpose/orbit | controls | final label |
|---|---:|---:|---:|---|---|---|---|
| SU(3)_2 | 6 | 2.913e-15 | 3.205e-15 | PASS | PASS | PASS_NEGATIVE_CONTROL | **SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED** |
| SU(2)_3 | 4 | 7.134e-15 | 1.776e-15 | PASS | PASS | PASS_NEGATIVE_CONTROL | **SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED** |
| SU(4)_2 | 10 | 4.362e-15 | 7.156e-15 | PASS | PASS | PASS_NEGATIVE_CONTROL | **SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED** |
| SU(2)_4 | 5 | 7.134e-15 | 1.776e-15 | PASS | PASS | PASS_NEGATIVE_CONTROL | **SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED** |
| SU(5)_2 | 15 | 7.891e-15 | 3.079e-14 | PASS | PASS | PASS_NEGATIVE_CONTROL | **SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED** |
| SU(2)_5 | 6 | 1.149e-14 | 7.105e-15 | PASS | PASS | PASS_NEGATIVE_CONTROL | **SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED** |
| SU(4)_3 | 20 | 1.753e-14 | 3.638e-14 | PASS | PASS | PASS_NEGATIVE_CONTROL | **SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED** |
| SU(3)_4 | 15 | 1.404e-14 | 2.235e-14 | PASS | PASS | PASS_NEGATIVE_CONTROL | **SUN_NEURAL_PRIMARY_SECTOR_CERTIFIED** |

## Pair compatibility

| pair | mapped weights | status | notes |
|---|---:|---|---|
| SU(3)_2 <-> SU(2)_3 | 6/6 | PASS | well_defined=True; bijective=True; failures=[] |
| SU(4)_2 <-> SU(2)_4 | 10/10 | PASS | well_defined=True; bijective=True; failures=[] |
| SU(5)_2 <-> SU(2)_5 | 15/15 | PASS | well_defined=True; bijective=True; failures=[] |
| SU(4)_3 <-> SU(3)_4 | 20/20 | PASS | well_defined=True; bijective=True; failures=[] |

## Safe upgraded claim

The tested SU(N)_K theories now have certified neural affine-current and neural primary/readout sectors: every integrable highest weight in the tested alcoves has a current-primary OPE module for the certified neural currents, with simple-current and transpose/orbit label compatibility. Level-rank fusion remains target-modular/cominimal until a neural Verlinde or conformal-block bridge is certified.

This still does not certify neural Verlinde fusion or neural conformal-block level-rank closure.
