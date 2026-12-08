from random import Random

import pytest

from reed_solomon import DecodedWord, RS, UncorrectableError

# the generator and parity here come from the assignment PDF.
MESSAGE = bytes(range(223))
GENERATOR = bytes.fromhex(
    "01 74 40 34 AE 36 7E 10 C2 A2 21 21 9D B0 C5 E1"
    " 0C 3B 37 FD E4 94 2F B3 B9 18 8A FD 14 8E 37 AC 58"
)
PARITY = bytes.fromhex("41841183b11fdb537421939696cda70e1db5c86684af222564b89cc6069f172e")
CODEWORD = MESSAGE + PARITY


@pytest.fixture
def codec():
    return RS(255, 223, 8)


def test_published_generator_parity_and_clean_syndromes(codec):
    assert bytes(codec.generator) == GENERATOR
    assert codec.encode(MESSAGE) == CODEWORD
    assert codec.syndromes(CODEWORD) == (0,) * 32
    assert codec.decode(CODEWORD) == DecodedWord(MESSAGE, CODEWORD, ())


def test_published_four_error_vector(codec):
    received = bytearray(CODEWORD)
    for position, error in enumerate((0x01, 0x02, 0x04, 0x08)):
        received[position] ^= error

    assert received[:8].hex() == "0103060b04050607"
    assert codec.syndromes(received)[:8] == (0x0F, 0x00, 0x5E, 0x15, 0x9A, 0x18, 0x21, 0x94)
    assert codec.decode(received) == DecodedWord(MESSAGE, CODEWORD, (0, 1, 2, 3))


def test_sixteen_errors_across_message_and_parity(codec):
    # hit both the message and the parity, including the two ends of the word.
    positions = (0, 1, 9, 15, 44, 80, 119, 147, 176, 199, 222, 223, 230, 242, 253, 254)
    received = bytearray(CODEWORD)
    for position, error in zip(positions, range(1, 17), strict=True):
        received[position] ^= error

    assert codec.decode(received) == DecodedWord(MESSAGE, CODEWORD, positions)


@pytest.mark.parametrize("count", range(17))
def test_round_trip_for_each_correctable_error_count(codec, count):
    rng = Random(2200 + count)
    message = rng.randbytes(223)
    codeword = codec.encode(message)
    assert codeword[:223] == message
    assert codec.syndromes(codeword) == (0,) * 32

    positions = tuple(sorted(rng.sample(range(255), count)))
    received = bytearray(codeword)
    for position in positions:
        received[position] ^= rng.randrange(1, 256)
    assert codec.decode(received) == DecodedWord(message, codeword, positions)


def test_zero_message_keeps_leading_zero_parity(codec):
    assert codec.encode(bytes(223)) == bytes(255)
    received = bytearray(255)
    received[-1] = 0xFF
    assert codec.decode(received) == DecodedWord(bytes(223), bytes(255), (254,))


@pytest.mark.parametrize("count", [17, 32])
def test_uncorrectable_errors_raise_a_specific_exception(codec, count):
    received = bytearray(CODEWORD)
    for position in range(count):
        received[position] ^= position + 1
    with pytest.raises(UncorrectableError, match="within 16 symbol errors"):
        codec.decode(received)


@pytest.mark.parametrize("parameters", [(254, 223, 8), (255, 224, 8), (255, 223, 7), (255.0, 223, 8)])
def test_codec_rejects_other_parameters(parameters):
    with pytest.raises(ValueError, match="Only n=255, k=223, m=8"):
        RS(*parameters)


@pytest.mark.parametrize("method, size", [("encode", 223), ("decode", 255)])
def test_codec_rejects_invalid_lengths_and_symbols(codec, method, size):
    operation = getattr(codec, method)
    for length in (size - 1, size + 1):
        with pytest.raises(ValueError, match=f"exactly {size} symbols"):
            operation([0] * length)
    for invalid_symbol in (-1, 256, "1", True, 1.0):
        with pytest.raises(ValueError, match=f"position {size - 1}"):
            operation([0] * (size - 1) + [invalid_symbol])
