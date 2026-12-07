"""Arithmetic in GF(2^8) with primitive polynomial 0x11D."""

FIELD_DEGREE = 8
FIELD_SIZE = 1 << FIELD_DEGREE
PRIMITIVE_POLYNOMIAL = 0x11D
PRIMITIVE_ELEMENT = 0x02
_ORDER = FIELD_SIZE - 1


class GF256:
    """Operate on field elements represented by integers from 0 to 255."""

    def __init__(self) -> None:
        exponents = [0] * _ORDER
        logarithms = [-1] * FIELD_SIZE
        value = 1
        for exponent in range(_ORDER):
            exponents[exponent] = value
            logarithms[value] = exponent
            value <<= 1
            if value & FIELD_SIZE:
                value ^= PRIMITIVE_POLYNOMIAL
        self.exponents = tuple(exponents)
        self.logarithms = tuple(logarithms)

    @staticmethod
    def add(a: int, b: int) -> int:
        return a ^ b

    subtract = add

    def multiply(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exponents[(self.logarithms[a] + self.logarithms[b]) % _ORDER]

    def divide(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("division by zero in GF(256)")
        if a == 0:
            return 0
        return self.exponents[(self.logarithms[a] - self.logarithms[b]) % _ORDER]

    def inverse(self, value: int) -> int:
        return self.divide(1, value)

    def power(self, value: int, exponent: int) -> int:
        if exponent == 0:
            return 1
        if value == 0:
            if exponent < 0:
                raise ZeroDivisionError("zero cannot be raised to a negative power")
            return 0
        return self.exponents[(self.logarithms[value] * exponent) % _ORDER]
