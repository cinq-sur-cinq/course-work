import pytest

from reed_solomon import GF256


@pytest.fixture
def field():
    return GF256()


def reference_product(a: int, b: int) -> int:
    """Multiply binary polynomials directly and then reduce modulo 0x11D."""
    product = 0
    for bit in range(8):
        if b & (1 << bit):
            product ^= a << bit
    for bit in range(14, 7, -1):
        if product & (1 << bit):
            product ^= 0x11D << (bit - 8)
    return product


def test_exponent_and_logarithm_tables(field):
    assert field.exponents[:9] == (1, 2, 4, 8, 16, 32, 64, 128, 0x1D)
    assert sorted(field.exponents) == list(range(1, 256))
    assert field.logarithms[0] == -1
    assert tuple(field.logarithms[element] for element in field.exponents) == tuple(range(255))


def test_addition_and_subtraction_are_xor(field):
    assert field.add(0xF0, 0xAA) == 0x5A
    assert field.subtract(0xF0, 0xAA) == 0x5A
    assert field.add(0xE2, 0xE2) == 0


def test_every_product_agrees_with_direct_polynomial_reduction(field):
    for a in range(256):
        for b in range(256):
            assert field.multiply(a, b) == reference_product(a, b), (a, b)


def test_division_and_inverse(field):
    for value in range(1, 256):
        assert field.multiply(value, field.inverse(value)) == 1
        assert field.divide(field.multiply(0xE7, value), value) == 0xE7
        assert field.divide(0, value) == 0
    with pytest.raises(ZeroDivisionError):
        field.inverse(0)
    with pytest.raises(ZeroDivisionError):
        field.divide(0, 0)


def test_powers_cover_zero_and_negative_exponents(field):
    assert field.power(0, 0) == 1
    assert field.power(0, 5) == 0
    assert field.power(2, 255) == 1
    assert field.power(2, 263) == 0x1D
    assert field.power(0xA7, -1) == field.inverse(0xA7)
    assert field.power(0xA7, -2) == field.power(field.inverse(0xA7), 2)
    with pytest.raises(ZeroDivisionError):
        field.power(0, -1)
