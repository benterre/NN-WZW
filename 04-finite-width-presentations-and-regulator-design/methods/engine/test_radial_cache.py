"""Bitwise comparisons of bounded cached and original finite integrals."""
import numpy as np
import pytest

from models import build_models
from shared_coefficients import compile_observable, RadialEvaluator
from kernel_dag import compile_kernel_dag
from dag_engine import evaluate_dag
from radial_cache import CachedRadialEvaluator


@pytest.mark.parametrize("regulator", ["exponential", "smooth-ir", "symmetric"])
def test_all_coefficients_and_floors_are_bitwise_equal(regulator):
    model = build_models()["B32"]
    graph = compile_kernel_dag(compile_observable([model["stress"]]*2, model["lambdas"]))
    args = ([-2., 0., 4.], (.91+.22j, -.17+.13j))
    params = dict(ir=.07, uv=4., epsilon=.2, order=24, regulator=regulator)
    expected, reference = evaluate_dag(graph, RadialEvaluator(*args, **params))
    cached = CachedRadialEvaluator(*args, max_cache_bytes=65536, **params)
    actual, diagnostic = evaluate_dag(graph, cached)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(diagnostic["roundoff_indicator"], reference["roundoff_indicator"])
    np.testing.assert_array_equal(diagnostic["absolute_term_sum"], reference["absolute_term_sum"])
    info = cached.cache_info()
    assert info["peak_weight_bytes"] <= info["max_cache_bytes"]
    assert info["weight_hits"] > 0
    assert info["weight_evictions"] > 0


def test_301_alpha_same_nodes_and_uncached_large_matrix():
    args = (np.linspace(-2, 4, 301), (.91+.22j, -.17+.13j, .32-.48j))
    params = dict(ir=.07, uv=20., epsilon=.2, order=36)
    reference = RadialEvaluator(*args, **params)
    cached = CachedRadialEvaluator(*args, max_cache_bytes=1024, **params)
    for symbol in ((1, 2, (1,-1,0)), (3, 5, (2,-1,1)), (5, 6, (1,1,-2))):
        np.testing.assert_array_equal(cached.radial(symbol), reference.radial(symbol))
        np.testing.assert_array_equal(cached.radial_absolute[symbol], reference.radial_absolute[symbol])
    assert cached.cache_info()["retained_weight_bytes"] == 0
