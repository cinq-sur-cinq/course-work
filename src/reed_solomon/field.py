"""Byte math for the codec, using the field polynomial 0x11D."""

FIELD_DEGREE = 8
FIELD_SIZE = 1 << FIELD_DEGREE
PRIMITIVE_POLYNOMIAL = 0x11D
PRIMITIVE_ELEMENT = 0x02
_ORDER = FIELD_SIZE - 1


class GF256:
    """Each field element fits in one byte."""

    def __init__(self) -> None:
        exponents = [0] * _ORDER
        logarithms = [-1] * FIELD_SIZE
        value = 1
        for exponent in range(_ORDER):
            exponents[exponent] = value
            logarithms[value] = exponent
            # alpha is 2, so shift left and fold the x^8 term back into the byte.
            value <<= 1
            if value & FIELD_SIZE:
                value ^= PRIMITIVE_POLYNOMIAL
        self.exponents = tuple(exponents)
        self.logarithms = tuple(logarithms)

    @staticmethod
    def add(a: int, b: int) -> int:
        # add and subtract both come down to XOR here.
        return a ^ b

    subtract = add

    def multiply(self, a: int, b: int) -> int:
        """Add the logs. Powers wrap around after 255 steps."""
        if a == 0 or b == 0:
            return 0
        return self.exponents[(self.logarithms[a] + self.logarithms[b]) % _ORDER]

    def divide(self, a: int, b: int) -> int:
        """Same idea as multiply, with the logs subtracted."""
        if b == 0:
            raise ZeroDivisionError("division by zero in GF(256)")
        if a == 0:
            return 0
        return self.exponents[(self.logarithms[a] - self.logarithms[b]) % _ORDER]

    def inverse(self, value: int) -> int:
        return self.divide(1, value)

    def power(self, value: int, exponent: int) -> int:
        """Multiply the log by the exponent and wrap back into the table."""
        # handle zero before going near the log table. zero has no log.
        if exponent == 0:
            return 1
        if value == 0:
            if exponent < 0:
                raise ZeroDivisionError("zero cannot be raised to a negative power")
            return 0
        return self.exponents[(self.logarithms[value] * exponent) % _ORDER]
