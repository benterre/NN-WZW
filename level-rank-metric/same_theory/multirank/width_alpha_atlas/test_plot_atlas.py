import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("plot_atlas", Path(__file__).with_name("plot_atlas.py"))
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def test_grid_rejects_repeated_integer_widths():
    with pytest.raises(ValueError, match="distinct"):
        plot.check_grid(np.array([1, 1, 4]), np.array([-1., 0, 1.]), np.ones((3, 3)))
    with pytest.raises(ValueError, match="positive integers"):
        plot.check_grid(np.array([1, 2.5, 4]), np.array([-1., 0, 1.]), np.ones((3, 3)))


def test_status_distinguishes_exact_unresolved_and_failed():
    error = np.array([[0., 1e-20, 1., np.nan]])
    floor = np.array([[0., 1e-18, 1e-8, 1.]])
    assert plot.cell_status(error, floor, error == 0).tolist() == [[1, 2, 0, 3]]
    with pytest.raises(ValueError, match="exact-zero"):
        plot.cell_status(np.ones((1, 1)), np.zeros((1, 1)), np.ones((1, 1), bool))


def test_disconnected_near_minima_are_not_filled_as_one_band():
    error = np.array([[1.], [10.], [1.02]])
    result = plot.optimum_data(np.array([-1., 0., 1.]), error, np.zeros_like(error), np.zeros_like(error, bool))
    assert result["near_optimal"].ravel().tolist() == [True, False, True]
    assert result["status"].tolist() == [1]


def test_flat_exact_zero_has_no_arbitrary_alpha_selection():
    error = np.zeros((3, 3))
    result = plot.optimum_data(np.array([-1., 0., 1.]), error, error, np.ones_like(error, bool))
    assert np.all(result["status"] == 5)
    assert np.all(np.isnan(result["alpha_star"]))


def test_dominance_does_not_invent_zero_ratios():
    ea = np.array([0., 0., 2., 2., 2.])
    eb = np.array([0., 2., 0., 20., 2.])
    sa = np.array([1, 1, 0, 0, 2])
    sb = np.array([1, 0, 1, 0, 0])
    ratio, status = plot.dominance_data(ea, eb, sa, sb)
    assert status.tolist() == [1, 2, 3, 0, 4]
    assert ratio[3] == pytest.approx(1.)
    assert np.all(np.isnan(ratio[[0, 1, 2, 4]]))


def test_merged_vectors_preserve_cell_colors():
    codes = np.array([[1, 1, 2], [0, 2, 2]])
    vertices, ids = plot._runs_vertices(codes, np.arange(4), np.arange(3))
    assert ids.tolist() == [1, 2, 0, 2]
    assert vertices.shape == (4, 4, 2)
    assert np.array_equal(vertices[0], [[0, 0], [2, 0], [2, 1], [0, 1]])


def test_shared_groups_do_not_mix_component_with_sector_or_extension_bank():
    assert plot.scale_group({"kind": "component", "family": "JJ"}) != plot.scale_group({"kind": "sector", "family": "JJ"})
    assert plot.scale_group({"kind": "aggregate", "family": "bank", "scope": "Cartan-sector only"}) != plot.scale_group({"kind": "aggregate", "family": "bank", "scope": "current and stress"})


def test_five_percent_band_does_not_make_a_resolved_minimum_flat():
    error = np.array([[1.], [1.01], [1.02]])
    result = plot.optimum_data(np.array([-1., 0., 1.]), error, np.zeros_like(error), np.zeros_like(error, bool))
    assert result["near_optimal"].all()
    assert result["status"].tolist() == [1]
    assert result["alpha_star"].tolist() == [-1.]


def test_unresolved_zero_is_not_an_algebraic_zero():
    error = np.array([[2.], [0.], [3.]])
    floor = np.full_like(error, 1e-12)
    result = plot.optimum_data(np.array([-1., 0., 1.]), error, floor, np.zeros_like(error, bool))
    assert result["status"].tolist() == [3]
    assert result["cell_status"].ravel().tolist() == [0, 2, 0]
