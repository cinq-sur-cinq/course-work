"""Systematic RS(255, 223) over GF(256)."""

from collections.abc import Sequence

from .field import FIELD_DEGREE, FIELD_SIZE, PRIMITIVE_ELEMENT, GF256
from .polynomial import Polynomials

N = 255
K = 223
M = FIELD_DEGREE
FIRST_ROOT = 0
PARITY_SYMBOLS = N - K
MAX_ERRORS = PARITY_SYMBOLS // 2


def _validated_bytes(symbols: Sequence[int], size: int, name: str) -> bytes:
    if len(symbols) != size:
        raise ValueError(f"{name} must contain exactly {size} symbols")
    for position, symbol in enumerate(symbols):
        if type(symbol) is not int or not 0 <= symbol < FIELD_SIZE:
            raise ValueError(f"{name} symbol at position {position} must be an integer from 0 to 255")
    return bytes(symbols)


class RS:
    """A fixed-length Reed–Solomon codec with its first generator root at 1."""

    def __init__(self, n: int = N, k: int = K, m: int = M) -> None:
        if any(type(value) is not int for value in (n, k, m)) or (n, k, m) != (N, K, M):
            raise ValueError(f"Only n={N}, k={K}, m={M} is supported")
        self.n, self.k, self.m = n, k, m
        self.field = GF256()
        self._polynomials = Polynomials(self.field)
        self._roots = tuple(
            self.field.power(PRIMITIVE_ELEMENT, exponent)
            for exponent in range(FIRST_ROOT, FIRST_ROOT + PARITY_SYMBOLS)
        )
        self.generator = tuple(self._polynomials.from_roots(self._roots))

    def encode(self, message: Sequence[int]) -> bytes:
        """Return the message followed by its 32 parity symbols."""
        data = _validated_bytes(message, self.k, "message")
        _, remainder = self._polynomials.divmod(data + bytes(PARITY_SYMBOLS), self.generator)
        return data + bytes(remainder).rjust(PARITY_SYMBOLS, b"\x00")

    def syndromes(self, codeword: Sequence[int]) -> tuple[int, ...]:
        """Evaluate the received polynomial at the generator roots."""
        data = _validated_bytes(codeword, self.n, "codeword")
        return tuple(self._polynomials.evaluate(data, root) for root in self._roots)
