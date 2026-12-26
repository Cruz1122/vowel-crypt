"""Vowel Crypt: deterministic speech-like mumbling from vowel transitions."""

__version__ = "0.2.0"

from .bank import Bank, BankValidationError, Unit, load_bank
from .dialects import (
    DIALECTS,
    DIALECT_ALIASES,
    DIALECT_CODES,
    OPTIONAL_DIALECT_CODES,
    TARGET_DIALECT_CODES,
    TARGET_LANGUAGE_COUNT,
    Dialect,
    get_dialect,
    resolve_dialect_code,
)
from .errors import RenderError, TextError
from .synth import RenderResult, render

__all__ = [
    "__version__",
    "Bank",
    "BankValidationError",
    "Dialect",
    "DIALECTS",
    "DIALECT_ALIASES",
    "DIALECT_CODES",
    "OPTIONAL_DIALECT_CODES",
    "TARGET_DIALECT_CODES",
    "TARGET_LANGUAGE_COUNT",
    "RenderError",
    "RenderResult",
    "TextError",
    "Unit",
    "get_dialect",
    "load_bank",
    "render",
    "resolve_dialect_code",
]
