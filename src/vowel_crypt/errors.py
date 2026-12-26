"""Exception types shared by Vowel Crypt modules."""

from __future__ import annotations


class VowelCryptError(Exception):
    """Base class for expected, user-facing errors."""


class BankValidationError(VowelCryptError, ValueError):
    """Raised when a vowel bank fails schema, containment, or audio checks."""


class TextError(VowelCryptError, ValueError):
    """Raised when input text cannot be turned into vowel events."""


class RenderError(VowelCryptError, ValueError):
    """Raised when a valid bank cannot render a requested text or dialect."""
