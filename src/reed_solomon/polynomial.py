"""GF(256) polynomials with coefficients in descending degree order."""

from collections.abc import Iterable, Sequence

from .field import GF256


def _trim(coefficients: Sequence[int]) -> list[int]:
    """Remove leading zeroes, representing the zero polynomial as [0]."""
    for index, coefficient in enumerate(coefficients):
        if coefficient:
            return list(coefficients[index:])
    return [0]


class Polynomials:
    """Perform polynomial operations using the supplied field."""

    def __init__(self, field: GF256) -> None:
        self.field = field

    def add(self, left: Sequence[int], right: Sequence[int]) -> list[int]:
        size = max(len(left), len(right))
        result = [0] * size
        for coefficients in (left, right):
            for index, coefficient in enumerate(coefficients, size - len(coefficients)):
                result[index] = self.field.add(result[index], coefficient)
        return _trim(result)

    def multiply(self, left: Sequence[int], right: Sequence[int]) -> list[int]:
        result = [0] * (len(left) + len(right) - 1)
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                result[i + j] ^= self.field.multiply(a, b)
        return _trim(result)

    def divmod(
        self, dividend: Sequence[int], divisor: Sequence[int]
    ) -> tuple[list[int], list[int]]:
        remainder = _trim(dividend)
        divisor = _trim(divisor)
        if divisor == [0]:
            raise ZeroDivisionError("division by the zero polynomial")

        quotient = [0] * (len(remainder) - len(divisor) + 1)
        for i in range(len(quotient)):
            factor = self.field.divide(remainder[i], divisor[0])
            quotient[i] = factor
            if factor:
                for j, coefficient in enumerate(divisor):
                    remainder[i + j] ^= self.field.multiply(factor, coefficient)
        return _trim(quotient), _trim(remainder)

    def evaluate(self, coefficients: Sequence[int], point: int) -> int:
        value = 0
        for coefficient in coefficients:
            value = self.field.multiply(value, point) ^ coefficient
        return value

    def derivative(self, coefficients: Sequence[int]) -> list[int]:
        degree = len(coefficients) - 1
        result = [
            coefficient if (degree - index) % 2 else 0
            for index, coefficient in enumerate(coefficients[:-1])
        ]
        return _trim(result)

    def from_roots(self, roots: Iterable[int]) -> list[int]:
        result = [1]
        for root in roots:
            result = self.multiply(result, [1, root])
        return result
