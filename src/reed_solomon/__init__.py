"""Reed–Solomon coursework package."""

from .codec import DecodedWord, RS, UncorrectableError
from .field import GF256

__all__ = ["DecodedWord", "GF256", "RS", "UncorrectableError"]
