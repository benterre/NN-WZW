"""Optional DAG evaluator against the frozen direct numerical recurrence."""
import numpy as np
import pytest
from models import build_models
from shared_coefficients import compile_observable, RadialEvaluator, CompiledObservable
from dag_engine import compile_dag, evaluate_dag, save_dag, load_dag


@pytest.mark.parametrize("model_id", ["A23", "A32", "B23", "B32"])
@pytest.mark.parametrize("sharing", ["shared", "independent-pairs"])
def test_stress_dag_against_recursive_evaluator(model_id, sharing):
    model = build_models()[model_id]
    compiled = compile_observable([model["stress"]]*2, model["lambdas"], sharing=sharing,
                   scalar_phases="shared" if sharing == "shared" else "independent",
                   ghost_convention="draft" if sharing == "shared" else "symmetric")
    graph = compile_dag(compiled, readout_hash=model["readout_hash"])
    parameters = dict(ir=.07, uv=4., epsilon=.2, order=24)
    alpha, points = [-.4, .15, .7], (.91+.22j, -.17+.13j)
    expected, reference_diagnostic = RadialEvaluator(alpha, points, **parameters).coefficients(compiled)
    actual, diagnostic = evaluate_dag(graph, RadialEvaluator(alpha, points, **parameters))
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-10)
    assert np.all(abs(actual-expected) <= diagnostic["roundoff_indicator"]
                  + reference_diagnostic["roundoff_indicator"] + 1e-12)
    assert diagnostic["numeric_peak_live_bytes"] > 0
    assert graph.metadata["readout_hash"] == model["readout_hash"]


def test_301_alpha_cache_replay_and_serialization(tmp_path):
    model = build_models()["B23"]
    compiled = compile_observable([model["stress"]]*2, model["lambdas"])
    graph = compile_dag(compiled)
    save_dag(graph, tmp_path / "graph.pkl")
    restored = load_dag(tmp_path / "graph.pkl")
    alpha = np.linspace(-2, 4, 301)
    parameters = dict(ir=.07, uv=4., epsilon=.2, order=24, regulator="symmetric")
    points = (.91+.22j, -.17+.13j)
    expected, reference_diagnostic = RadialEvaluator(alpha, points, **parameters).coefficients(compiled)
    actual, diagnostic = evaluate_dag(restored, RadialEvaluator(alpha, points, **parameters))
    assert actual.shape == (6, 301)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=2e-5)
    assert np.all(abs(actual-expected) <= diagnostic["roundoff_indicator"]
                  + reference_diagnostic["roundoff_indicator"] + 1e-11)


def test_empty_graph_and_missing_insertion_guard():
    compiled = CompiledObservable({}, 2, "shared", "draft", "shared", {})
    graph = compile_dag(compiled)
    with pytest.raises(ValueError, match="One separated position"):
        evaluate_dag(graph, RadialEvaluator([0.], [1.]))
    actual, diagnostic = evaluate_dag(graph, RadialEvaluator([0.], [1., 0.]))
    assert actual.shape == (1, 1)
    assert not np.any(actual)
    assert not np.any(diagnostic["roundoff_indicator"])
