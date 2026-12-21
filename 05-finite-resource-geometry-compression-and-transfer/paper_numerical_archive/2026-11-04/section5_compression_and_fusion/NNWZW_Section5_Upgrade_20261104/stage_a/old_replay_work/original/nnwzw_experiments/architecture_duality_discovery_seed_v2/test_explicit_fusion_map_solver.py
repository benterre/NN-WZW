import numpy as np

from explicit_fusion_map_solver import recover_fusion_maps, tensor_residual


def fibonacci_tensor():
    # 1*x=x and x*x=1+x.
    return np.asarray(
        [
            [[1, 0], [0, 1]],
            [[0, 1], [1, 1]],
        ],
        dtype=int,
    )


def test_solver_recovers_complete_permuted_tensor_map():
    N = fibonacci_tensor()
    p = [0, 1]
    target = N[np.ix_(p, p, p)]
    phi = (1 + np.sqrt(5)) / 2
    cert = recover_fusion_maps(N, target, [1, phi], [1, phi])
    assert cert.passed
    assert cert.permutations == [[0, 1]]
    assert cert.complete_triples_checked == 8
    assert cert.maximum_tensor_residual == 0
    assert cert.automorphism_group_certified


def test_solver_rejects_nonisomorphic_same_dimension_ring():
    fib = fibonacci_tensor()
    z2 = np.asarray(
        [
            [[1, 0], [0, 1]],
            [[0, 1], [1, 0]],
        ],
        dtype=int,
    )
    cert = recover_fusion_maps(fib, z2, [1, (1 + np.sqrt(5)) / 2], [1, 1])
    assert not cert.passed
    assert cert.permutations == []


def test_tensor_residual_checks_every_triple():
    N = fibonacci_tensor()
    broken = N.copy()
    broken[1, 1, 1] += 1
    mismatches, residual = tensor_residual(N, broken, [0, 1])
    assert mismatches == 1
    assert residual == 1
