"""223 message bytes, 32 parity bytes. The message goes first."""

from collections.abc import Sequence
from dataclasses import dataclass

from .field import FIELD_DEGREE, FIELD_SIZE, PRIMITIVE_ELEMENT, GF256
from .polynomial import Polynomials

N = 255
K = 223
M = FIELD_DEGREE
FIRST_ROOT = 0
PARITY_SYMBOLS = N - K
MAX_ERRORS = PARITY_SYMBOLS // 2


class UncorrectableError(ValueError):
    """Raised when the decoder can't find a valid fix within 16 errors."""

    def __init__(self) -> None:
        super().__init__(f"The received word cannot be corrected within {MAX_ERRORS} symbol errors.")


@dataclass(frozen=True)
class DecodedWord:
    message: bytes
    codeword: bytes
    corrected_positions: tuple[int, ...]


def _validated_bytes(symbols: Sequence[int], size: int, name: str) -> bytes:
    # callers using the codec directly need the same size and byte checks.
    if len(symbols) != size:
        raise ValueError(f"{name} must contain exactly {size} symbols")
    for position, symbol in enumerate(symbols):
        if type(symbol) is not int or not 0 <= symbol < FIELD_SIZE:
            raise ValueError(f"{name} symbol at position {position} must be an integer from 0 to 255")
    return bytes(symbols)


class RS:
    """RS(255, 223), with the generator roots starting at alpha^0."""

    def __init__(self, n: int = N, k: int = K, m: int = M) -> None:
        if any(type(value) is not int for value in (n, k, m)) or (n, k, m) != (N, K, M):
            raise ValueError(f"Only n={N}, k={K}, m={M} is supported")
        self.n, self.k, self.m = n, k, m
        self.field = GF256()
        self._polynomials = Polynomials(self.field)
        # every valid codeword evaluates to zero at these 32 roots.
        self._roots = tuple(
            self.field.power(PRIMITIVE_ELEMENT, exponent)
            for exponent in range(FIRST_ROOT, FIRST_ROOT + PARITY_SYMBOLS)
        )
        self.generator = tuple(self._polynomials.from_roots(self._roots))

    def encode(self, message: Sequence[int]) -> bytes:
        """Keep the original message up front and append its parity."""
        data = _validated_bytes(message, self.k, "message")
        # shift the message by 32 places before dividing. Pad the remainder
        # back out in case long division trimmed any leading zeros.
        _, remainder = self._polynomials.divmod(data + bytes(PARITY_SYMBOLS), self.generator)
        return data + bytes(remainder).rjust(PARITY_SYMBOLS, b"\x00")

    def syndromes(self, codeword: Sequence[int]) -> tuple[int, ...]:
        """Check the received word at each generator root."""
        data = _validated_bytes(codeword, self.n, "codeword")
        return tuple(self._polynomials.evaluate(data, root) for root in self._roots)

    def decode(self, codeword: Sequence[int]) -> DecodedWord:
        """Work out where the errors are, then what to XOR into those bytes."""
        syndromes = self.syndromes(codeword)
        received = bytes(codeword)
        # all zeros means this word is already valid.
        if not any(syndromes):
            return DecodedWord(received[:self.k], received, ())

        locator = self._berlekamp_massey(syndromes)
        # the locator degree tells us how many distinct bad positions to expect.
        error_count = len(locator) - 1
        if not 1 <= error_count <= MAX_ERRORS:
            raise UncorrectableError()

        roots = self._chien_search(locator)
        if len(roots) != error_count:
            raise UncorrectableError()

        magnitudes = self._forney_magnitudes(syndromes, locator, roots)
        corrected = bytearray(received)
        for (position, _), magnitude in zip(roots, magnitudes, strict=True):
            corrected[position] ^= magnitude

        # check the fixed word against every generator root before returning it.
        if any(self.syndromes(corrected)):
            raise UncorrectableError()
        result = bytes(corrected)
        return DecodedWord(result[:self.k], result, tuple(position for position, _ in roots))

    def _berlekamp_massey(self, syndromes: Sequence[int]) -> list[int]:
        """Find the shortest recurrence that fits the syndromes."""
        # low powers first for the recurrence. Flip the order again at the end.
        locator = [1] + [0] * len(syndromes)
        previous = locator.copy()
        degree = 0
        shift = 1
        last_discrepancy = 1

        for index, value in enumerate(syndromes):
            # XOR the actual syndrome with the one predicted by the recurrence.
            discrepancy = value
            for power in range(1, degree + 1):
                discrepancy ^= self.field.multiply(locator[power], syndromes[index - power])
            if discrepancy == 0:
                shift += 1
                continue

            saved = locator.copy()
            # shift and scale the saved polynomial to cancel this discrepancy.
            scale = self.field.divide(discrepancy, last_discrepancy)
            for power, coefficient in enumerate(previous[:len(locator) - shift], start=shift):
                locator[power] ^= self.field.multiply(scale, coefficient)
            if 2 * degree <= index:
                # the recurrence grew, so save its old state for the next update.
                degree = index + 1 - degree
                previous = saved
                last_discrepancy = discrepancy
                shift = 1
            else:
                shift += 1

        return list(reversed(locator[:degree + 1]))

    def _chien_search(self, locator: Sequence[int]) -> list[tuple[int, int]]:
        """Try each byte position and keep the ones where the locator is zero."""
        roots = []
        for position in range(self.n):
            # byte 0 goes with x^(n-1), so test alpha^-(n-1) there.
            exponent = self.n - 1 - position
            inverse_root = self.field.power(PRIMITIVE_ELEMENT, -exponent)
            if self._polynomials.evaluate(locator, inverse_root) == 0:
                roots.append((position, inverse_root))
        return roots

    def _forney_magnitudes(
        self,
        syndromes: Sequence[int],
        locator: Sequence[int],
        roots: Sequence[tuple[int, int]],
    ) -> list[int]:
        """Find the byte to XOR at each position found by Chien search."""
        # keep degrees 0 through 31 of syndrome times locator. That's Omega.
        product = self._polynomials.multiply(tuple(reversed(syndromes)), locator)
        evaluator = product[-PARITY_SYMBOLS:]
        derivative = self._polynomials.derivative(locator)
        magnitudes = []
        for _, inverse_root in roots:
            numerator = self._polynomials.evaluate(evaluator, inverse_root)
            denominator = self._polynomials.evaluate(derivative, inverse_root)
            if numerator == 0 or denominator == 0:
                raise UncorrectableError()
            ratio = self.field.divide(numerator, denominator)
            # the X^(1-b) factor accounts for where the generator roots start.
            root = self.field.inverse(inverse_root)
            magnitudes.append(self.field.multiply(ratio, self.field.power(root, 1 - FIRST_ROOT)))
        return magnitudes
