import numpy as np
import pytest
from models import build_models
from shared_coefficients import compile_observable, RadialEvaluator
from gaussian_paths import GaussianReadoutEvaluator


@pytest.mark.parametrize("model_id", ["A23", "A32", "B23", "B32"])
@pytest.mark.parametrize("regulator", ["exponential", "smooth-ir", "symmetric"])
def test_gaussian_path_matches_finite_constant_coefficient(model_id, regulator):
    model = build_models()[model_id]
    compiled = compile_observable([model["stress"]] * 2, model["lambdas"])
    z = (1.11 + .17j, .21 - .25j)
    law = dict(ir=.03, uv=20, epsilon=.15, regulator=regulator, order=32)
    observed = GaussianReadoutEvaluator(z, **law).evaluate(compiled)
    reference, _ = RadialEvaluator([-.7, 0, 1.2], z, **law).coefficients(compiled)
    np.testing.assert_allclose(observed, reference[0], rtol=3e-10, atol=3e-10)
