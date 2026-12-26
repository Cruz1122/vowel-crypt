"""Vowel bank v1 loading and validation.

Format (JSON):
    {
      "version": 1,
      "name": "Bank name",
      "units": [
        {"from": "a", "to": "e", "file": "recording.wav", "start": 0.2, "end": 0.42}
      ],
      "dialect": {"code": "es-CO", "notes": "optional bank metadata"}
    }

Vowel labels are the shared classes a/e/i/o/u. A unit with from == to is an
isolated vowel and acts as the fallback for single vowels or repeated letters
when no between-vowel transition is available.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .audio import inspect_wav
from .errors import BankValidationError

VOWELS: tuple[str, ...] = ("a", "e", "i", "o", "u")
BANK_VERSION = 1
MIN_UNIT_SECONDS = 0.01
MIN_SEGMENT_SAMPLES = 16
MIN_UNIT_SECONDS_DISPLAY = "0.01"


@dataclass(frozen=True)
class Unit:
    """One labeled recording span inside a WAV file."""

    index: int
    from_vowel: str
    to_vowel: str
    file: str
    path: Path
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Bank:
    """Validated vowel bank."""

    path: Path
    name: str
    version: int
    units: tuple[Unit, ...]
    dialect_metadata: Any = None
    _by_label: dict[tuple[str, str], tuple[Unit, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        grouped: dict[tuple[str, str], list[Unit]] = {}
        for unit in self.units:
            grouped.setdefault((unit.from_vowel, unit.to_vowel), []).append(unit)
        self._by_label = {label: tuple(items) for label, items in grouped.items()}

    def units_for(self, from_vowel: str, to_vowel: str) -> tuple[Unit, ...]:
        """All units matching a label, in bank file order."""
        return self._by_label.get((from_vowel, to_vowel), ())

    def has_transition(self, from_vowel: str, to_vowel: str) -> bool:
        """True when a distinct between-vowel transition is available."""
        return from_vowel != to_vowel and bool(self.units_for(from_vowel, to_vowel))

    def labels(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._by_label)


def _bank_error(message: str) -> BankValidationError:
    return BankValidationError(message)


def _unit_error(index: int, message: str) -> BankValidationError:
    return BankValidationError(f"units[{index}]: {message}")


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_vowel(value: Any, field_name: str, index: int) -> str:
    if field_name not in value:
        raise _unit_error(index, f"missing required field '{field_name}'")
    raw = value[field_name]
    if not isinstance(raw, str) or raw not in VOWELS:
        allowed = ", ".join(VOWELS)
        raise _unit_error(
            index,
            f"field '{field_name}' must be one of {allowed} (got {raw!r})",
        )
    return raw


def _validate_duration_fields(unit_dict: dict[str, Any], index: int) -> tuple[float, float]:
    for field_name in ("start", "end"):
        if field_name not in unit_dict:
            raise _unit_error(index, f"missing required field '{field_name}'")
        if not _is_finite_number(unit_dict[field_name]):
            raise _unit_error(
                index,
                f"field '{field_name}' must be a finite number in seconds (got {unit_dict[field_name]!r})",
            )
    start = float(unit_dict["start"])
    end = float(unit_dict["end"])
    if start < 0.0:
        raise _unit_error(index, f"field 'start' must be >= 0 seconds (got {start})")
    if end <= start:
        raise _unit_error(
            index, f"field 'end' ({end}) must be greater than 'start' ({start})"
        )
    return start, end


def _resolve_audio_path(root: Path, raw_file: Any, index: int) -> tuple[str, Path]:
    if "file" not in raw_file:
        raise _unit_error(index, "missing required field 'file'")
    file_value = raw_file["file"]
    if not isinstance(file_value, str) or not file_value.strip():
        raise _unit_error(index, f"field 'file' must be a non-empty path string (got {file_value!r})")
    if "\x00" in file_value:
        raise _unit_error(index, "field 'file' contains an invalid NUL byte")
    if "://" in file_value:
        raise _unit_error(
            index,
            f"field 'file' must be a local relative path inside the bank directory; URL downloads are not supported (got {file_value!r})",
        )
    relative = Path(file_value)
    if relative.is_absolute() or file_value.startswith("~"):
        raise _unit_error(
            index,
            f"field 'file' must be a relative path inside the bank directory; absolute paths are not allowed (got {file_value!r})",
        )
    candidate = root / relative
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise _unit_error(index, f"audio file not found: '{file_value}'") from exc
    except OSError as exc:
        raise _unit_error(index, f"cannot access audio file '{file_value}': {exc}") from exc
    if not resolved.is_relative_to(root):
        raise _unit_error(
            index,
            f"field 'file' resolves outside the bank directory (path containment violation): '{file_value}'",
        )
    if not resolved.is_file():
        raise _unit_error(index, f"audio path is not a regular file: '{file_value}'")
    return file_value, resolved


def load_bank(path: str | Path) -> Bank:
    """Load and fully validate a v1 vowel bank and its referenced audio spans."""
    if isinstance(path, str) and "://" in path:
        raise _bank_error(
            "bank must be a local file path; URL downloads are not supported"
        )
    bank_path = Path(path).expanduser()
    if not bank_path.exists():
        raise _bank_error(f"bank file not found: '{bank_path}'")
    if bank_path.is_dir():
        raise _bank_error(f"bank path is a directory, expected a JSON file: '{bank_path}'")
    if not bank_path.is_file():
        raise _bank_error(f"bank path is not a regular file: '{bank_path}'")
    try:
        raw_text = bank_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise _bank_error(f"bank file '{bank_path}' is not valid UTF-8: {exc}") from exc
    except OSError as exc:
        raise _bank_error(f"cannot read bank file '{bank_path}': {exc}") from exc
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise _bank_error(
            f"bank file '{bank_path}' is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc

    if not isinstance(payload, dict):
        raise _bank_error(
            f"bank '{bank_path}' must contain a JSON object at the top level, got {type(payload).__name__}"
        )

    if "version" not in payload:
        raise _bank_error(f"bank '{bank_path}' is missing required field 'version' (expected 1)")
    version = payload["version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise _bank_error(
            f"bank version must be the integer 1, got {version!r} (in '{bank_path}')"
        )
    if version != BANK_VERSION:
        raise _bank_error(
            f"unsupported bank version {version} in '{bank_path}'; this tool supports version {BANK_VERSION}"
        )

    if "name" not in payload:
        raise _bank_error(f"bank '{bank_path}' is missing required field 'name'")
    name = payload["name"]
    if not isinstance(name, str) or not name.strip():
        raise _bank_error(f"field 'name' must be a non-empty string (got {name!r})")

    dialect_metadata = payload.get("dialect")
    if dialect_metadata is not None:
        if isinstance(dialect_metadata, str):
            if not dialect_metadata.strip():
                raise _bank_error("field 'dialect' must be a non-empty string or a JSON object")
        elif isinstance(dialect_metadata, dict):
            pass
        else:
            raise _bank_error(
                f"field 'dialect' must be a string or a JSON object (got {type(dialect_metadata).__name__})"
            )

    if "units" not in payload:
        raise _bank_error(f"bank '{bank_path}' is missing required field 'units'")
    raw_units = payload["units"]
    if not isinstance(raw_units, list):
        raise _bank_error(
            f"field 'units' must be a list of unit objects (got {type(raw_units).__name__})"
        )
    if not raw_units:
        raise _bank_error("field 'units' must be a non-empty list of unit objects")

    root = bank_path.resolve().parent
    units: list[Unit] = []
    for index, raw_unit in enumerate(raw_units):
        if not isinstance(raw_unit, dict):
            raise _unit_error(
                index,
                f"must be a JSON object describing a unit (got {type(raw_unit).__name__})",
            )
        from_vowel = _validate_vowel(raw_unit, "from", index)
        to_vowel = _validate_vowel(raw_unit, "to", index)
        file_value, resolved = _resolve_audio_path(root, raw_unit, index)
        start, end = _validate_duration_fields(raw_unit, index)

        try:
            info = inspect_wav(resolved)
        except ValueError as exc:
            raise _unit_error(index, f"invalid audio file '{file_value}': {exc}") from exc

        duration = end - start
        if duration + 1e-12 < MIN_UNIT_SECONDS:
            raise _unit_error(
                index,
                f"segment is too short: {duration:.4f}s is below the minimum {MIN_UNIT_SECONDS_DISPLAY}s (field 'end' minus 'start')",
            )
        end_tolerance = 0.5 / info.sample_rate + 1e-9
        if end > info.duration + end_tolerance:
            raise _unit_error(
                index,
                f"field 'end' ({end:.4f}s) exceeds audio duration {info.duration:.4f}s of '{file_value}' (bounds check)",
            )
        start_index = int(round(start * info.sample_rate))
        end_index = min(info.frames, int(round(end * info.sample_rate)))
        sample_count = end_index - start_index
        if sample_count < MIN_SEGMENT_SAMPLES:
            raise _unit_error(
                index,
                f"segment is too short: {sample_count} samples is below the minimum {MIN_SEGMENT_SAMPLES} samples (sample size check for '{file_value}' at {info.sample_rate} Hz)",
            )
        units.append(
            Unit(
                index=index,
                from_vowel=from_vowel,
                to_vowel=to_vowel,
                file=file_value,
                path=resolved,
                start=start,
                end=end,
            )
        )

    return Bank(
        path=bank_path.resolve(),
        name=name,
        version=version,
        units=tuple(units),
        dialect_metadata=dialect_metadata,
    )
