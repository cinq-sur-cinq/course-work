import pytest

from reed_solomon import GF256
from reed_solomon.polynomial import Polynomials


@pytest.fixture
def polys():
    return Polynomials(GF256())


def test_addition_right_aligns_coefficients_and_trims_leading_zeroes(polys):
    assert polys.add([5, 6, 9], [6, 2]) == [5, 0, 11]
    assert polys.add([5, 6, 9], [5, 6, 9]) == [0]


def test_multiplication_and_evaluation(polys):
    product = polys.multiply([1, 2], [1, 3])
    assert product == [1, 1, 6]
    assert polys.multiply(product, [0]) == [0]
    assert polys.evaluate(product, 4) == 18


def test_long_division_with_nonmonic_divisor(polys):
    quotient, remainder = polys.divmod([6, 12, 4, 3], [0, 2, 4])
    assert quotient == [3, 0, 2]
    assert remainder == [11]
    assert polys.divmod([4], [1, 2]) == ([0], [4])
    assert polys.divmod([0, 0], [2]) == ([0], [0])
    with pytest.raises(ZeroDivisionError):
        polys.divmod([1], [0, 0])


def test_formal_derivative_in_characteristic_two(polys):
    assert polys.derivative([9, 8, 7, 6, 5]) == [8, 0, 6]
    assert polys.derivative([9, 0, 5]) == [0]
    assert polys.derivative([9]) == [0]


def test_build_polynomial_from_roots(polys):
    roots = (0, 2, 3, 3)
    polynomial = polys.from_roots(iter(roots))
    assert len(polynomial) == len(roots) + 1
    assert polynomial[0] == 1
    assert all(polys.evaluate(polynomial, root) == 0 for root in roots)
    assert polys.evaluate(polys.derivative(polynomial), 3) == 0
    assert polys.from_roots(()) == [1]
