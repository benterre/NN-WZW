"""Offline checks of the atlas's defining numerical and metric requirements."""
from fractions import Fraction
import numpy as np
import pytest

from grid import integer_widths, polynomial_delta, summarize_minima
from verify_atlas import component_definitions, stable_delta, validate_grid
from verify_arrays import engineering_factor, family


def test_genuine_unique_grid_retains_every_power_of_two():
    alpha = np.linspace(-2, 2, 301)
    width = integer_widths()
    validate_grid(alpha, width)
    assert np.array_equal(width, np.sort(width))
    assert sum((width & (width-1)) == 0) == 19


def test_duplicate_width_pixels_are_not_accepted_as_new_widths():
    width = integer_widths()
    width[20] = width[19]
    with pytest.raises(AssertionError):
        validate_grid(np.linspace(-2, 2, 301), width)


def test_noninteger_or_missing_alpha_nodes_rejected():
    with pytest.raises(AssertionError):
        validate_grid(np.linspace(-2, 2, 301), integer_widths().astype(float))
    with pytest.raises(AssertionError):
        validate_grid(np.linspace(-2, 2, 201), integer_widths())


def test_all_inverse_width_powers_against_exact_rational_arithmetic():
    c = np.array([123456., 3+7j, -8+2j, 11-13j, -5+17j])
    widths = np.array([1, 3, 19, 262144])
    expected = []
    for m in widths:
        re = sum(Fraction(int(c[j].real), int(m)**j) for j in range(1, 5))
        im = sum(Fraction(int(c[j].imag), int(m)**j) for j in range(1, 5))
        expected.append(complex(float(re), float(im)))
    assert np.allclose(polynomial_delta(c, widths), expected, rtol=2e-15, atol=1e-15)
    assert np.allclose(stable_delta(c, widths), expected, rtol=2e-15, atol=1e-15)


def test_imaginary_bias_is_not_discarded_and_actual_cancellation_is_retained():
    value = polynomial_delta(np.array([7., 1j, -2j]), np.array([1, 2]))
    assert np.array_equal(value, np.array([-1j, 0j]))
    assert np.array_equal(abs(value), np.array([1., 0.]))


def test_exact_zero_sector_has_no_selected_alpha():
    e = np.zeros((301, 5))
    result = summarize_minima(np.linspace(-2, 2, 301), e, e, np.ones_like(e, bool))
    assert np.isnan(result['alpha_star']).all()
    assert np.all(result['minimum_status'] == 'exact_zero')
    assert np.all(result['cell_status'] == 1)


def test_resolution_indicator_does_not_replace_exact_zero_status():
    a = np.array([-1., 0., 1.])
    e = np.array([[1.], [1e-16], [2.]])
    f = np.full_like(e, 1e-14)
    result = summarize_minima(a, e, f, np.zeros_like(e, bool))
    assert result['minimum_status'][0] == 'unresolved'
    assert result['cell_status'][1, 0] == 2
    assert result['alpha_star'][0] == 0


def test_dense_cartan_and_matrix_units_use_physical_generator_norms():
    descriptions = component_definitions(3)
    z = (2+0j, 1+0j, .5+0j, .1+0j)
    assert descriptions['HH_2']['diagonal_generators'][0] == ['1', '0', '-1']
    assert engineering_factor(descriptions['HH_2'], z) == .25
    assert engineering_factor(descriptions['EF'], z) == .5
    assert family(descriptions['TH']) == 'TJ'
    assert family(descriptions['connected_HHHH_5']) == 'connected_JJJJ'
