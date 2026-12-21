"""Independent arithmetic checks for scientific grid evaluation and bracketing."""
import numpy as np
from grid_tools import width_grid, alpha_grid, evaluate_coefficients, optimum, bracket_alpha


def test_unique_integer_width_grid():
    widths = width_grid()
    assert widths.shape == (301,)
    assert widths[0] == 1 and widths[-1] == 2**18
    assert len(set(widths)) == 301
    assert set(2**np.arange(19)).issubset(widths)


def test_alpha_has_exact_zero_and_requested_bounds():
    for lower, upper in [(-2, 2), (-2, 6), (-8, 6)]:
        alpha = alpha_grid(lower, upper)
        assert len(alpha) == len(set(alpha)) == 301
        assert alpha[0] == lower and alpha[-1] == upper and 0 in alpha


def test_all_polynomial_powers_are_evaluated():
    c = np.arange(5 * 7 * 2).reshape(5, 7, 2) * (1 + 2j)
    m = np.array([1, 3, 57])
    actual = evaluate_coefficients(c, m)
    independent = sum(c[j, :, None, :] / m[None, :, None]**j for j in range(5))
    np.testing.assert_allclose(actual, independent)
    np.testing.assert_allclose(evaluate_coefficients(c, m, subtract_gaussian=True), independent - c[0, :, None, :])


def test_each_width_has_its_own_optimum():
    a = alpha_grid()
    errors = (a[:, None] - np.array([-.6, .2, 1.1]))**2 + .1
    result = optimum(a, errors, .0001)
    np.testing.assert_allclose(result.alpha_star, [-.6, .2, 1.1], atol=.014)
    assert not result.lower_edge_widths.any() and not result.upper_edge_widths.any()


def test_alpha_expansion_uses_new_nodes_and_brackets_both_realizations():
    evaluated = []
    def objective(a):
        evaluated.append(a.copy())
        return [((a[:, None] - v)**2 + .05, 1e-5) for v in [np.array([-.8, 3.2]), np.array([.4, 4.4])]]
    lower, upper, history = bracket_alpha(objective)
    assert lower <= -2 and upper > 4.4
    assert len(evaluated) == len(history) > 1
    assert evaluated[-1][-1] == upper
    assert not history[-1]["upper_boundary_active"]


def test_flat_integral_floor_has_no_spurious_unique_optimum():
    result = optimum(alpha_grid(), np.ones((301, 3)), .01)
    assert np.isnan(result.alpha_star).all()
    assert not result.lower_edge_widths.any() and not result.upper_edge_widths.any()
