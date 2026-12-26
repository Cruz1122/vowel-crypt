"""Command-line interface for Vowel Crypt."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from . import __version__
from .audio import write_wav
from .bank import load_bank
from .dialects import (
    DIALECTS,
    DIALECT_CODES,
    NOTE,
    OPTIONAL_DIALECT_CODES,
    TARGET_DIALECT_CODES,
    TARGET_LANGUAGE_COUNT,
    resolve_dialect_code,
)
from .errors import BankValidationError, RenderError, TextError, VowelCryptError
from .synth import render

_RENDER_EPILOG = (
    "Examples:\n"
    "  vowel-crypt render --bank bank.json --dialect es-CO "
    "--text 'Hola, mundo?' --seed 7 --out line.wav --timings line.json\n"
    "  vowel-crypt render --bank bank.json --dialect ru "
    "--text 'Привет, мир?' --seed 7 --out line.wav\n"
    "  vowel-crypt dialects\n"
    "  vowel-crypt validate --bank bank.json"
)


def _dialect_argument(value: str) -> str:
    try:
        return resolve_dialect_code(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vowel-crypt",
        description=(
            "Deterministic speech-like mumbling in nine languages from recorded vowel transitions."
        ),
        epilog=_RENDER_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    render_parser = subparsers.add_parser(
        "render",
        help="Render text to a WAV file",
        description=(
            "Render deterministic speech-like mumbling from text using a validated v1 vowel bank."
        ),
    )
    render_parser.add_argument(
        "--bank",
        required=True,
        metavar="PATH",
        help="Path to a v1 bank JSON file (local path; ~ is expanded)",
    )
    render_parser.add_argument(
        "--dialect",
        required=True,
        type=_dialect_argument,
        metavar="{" + ",".join(DIALECT_CODES) + "}",
        help=(
            "Stylized language/dialect preset or alias: en, es-CO, es-419, es-ES, "
            "pt, fr, de, ru, ja, zh, ar, plus optional it (native-script ru/ja/zh/ar "
            "also accept romanized fallback)"
        ),
    )
    render_parser.add_argument(
        "--text",
        required=True,
        metavar="TEXT",
        help="Text to mumble; vowels form the utterance and punctuation shapes cadence",
    )
    render_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        metavar="N",
        help="Integer seed for deterministic unit choice and subtle variation (default: 0)",
    )
    render_parser.add_argument(
        "--out",
        required=True,
        metavar="PATH.wav",
        help="Output WAV path (mono, 16-bit PCM, 44100 Hz)",
    )
    render_parser.add_argument(
        "--timings",
        metavar="PATH.json",
        help="Optional JSON path for render metadata and event timings",
    )

    dialects_parser = subparsers.add_parser(
        "dialects",
        help="List dialect presets and their phonetic/prosodic rules",
        description="List supported dialect presets with their documented rules.",
    )
    dialects_parser.add_argument(
        "--json",
        action="store_true",
        help="Print dialect rules as JSON",
    )

    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate a vowel bank file",
        description="Validate a v1 bank JSON file and all referenced audio spans.",
    )
    validate_parser.add_argument(
        "--bank",
        required=True,
        metavar="PATH",
        help="Path to a v1 bank JSON file",
    )
    validate_parser.add_argument(
        "--json",
        action="store_true",
        help="Print validation summary as JSON",
    )
    return parser


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=".vowel-crypt-", suffix=path.suffix or ".tmp", dir=str(path.parent)
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _cmd_render(args: argparse.Namespace) -> int:
    out_path = Path(args.out).expanduser()
    timings_path = Path(args.timings).expanduser() if args.timings else None
    targets = [out_path] if timings_path is None else [out_path, timings_path]
    resolved_targets = [target.resolve() for target in targets]
    if len(set(resolved_targets)) != len(resolved_targets):
        raise RenderError("--timings and --out must point to different paths")
    for target in targets:
        if target.is_dir():
            raise RenderError(f"output path is a directory, expected a regular file: '{target}'")

    bank = load_bank(args.bank)
    input_paths = {bank.path, *(unit.path for unit in bank.units)}
    for target, resolved in zip(targets, resolved_targets):
        if resolved in input_paths:
            raise RenderError(f"refusing to overwrite a bank input: '{target}'")
    result = render(bank, args.text, args.dialect, seed=args.seed)
    timing_text = None
    if timings_path is not None:
        timing_text = (
            json.dumps(result.metadata, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=".vowel-crypt-", suffix=".wav", dir=str(out_path.parent)
    )
    os.close(fd)
    temp_wav = Path(temp_name)
    try:
        write_wav(temp_wav, result.samples, result.metadata["sample_rate"])
        os.replace(temp_wav, out_path)
    except BaseException:
        temp_wav.unlink(missing_ok=True)
        raise
    if timings_path is not None and timing_text is not None:
        _atomic_write_bytes(timings_path, timing_text.encode("utf-8"))

    print(
        f"Rendered {result.metadata['frames']} frames "
        f"({result.metadata['duration_seconds']:.3f} s) to {out_path} "
        f"[dialect={result.metadata['dialect']}, seed={args.seed}]"
    )
    return 0


def _cmd_dialects(args: argparse.Namespace) -> int:
    if args.json:
        payload = {
            "dialects": [DIALECTS[code].to_dict() for code in DIALECT_CODES],
            "note": NOTE,
            "target_language_count": TARGET_LANGUAGE_COUNT,
            "target_dialects": list(TARGET_DIALECT_CODES),
            "optional_dialects": list(OPTIONAL_DIALECT_CODES),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print("Supported stylized language/dialect presets:")
    for code in DIALECT_CODES:
        dialect = DIALECTS[code]
        optional = " [optional; not counted in the nine-language target set]" if dialect.optional else ""
        print(f"  {code:<7} {dialect.label}{optional}")
        print(f"          {dialect.description}")
        if dialect.aliases:
            print(f"          aliases: {', '.join(dialect.aliases)}")
        for rule in dialect.phonetic_rules:
            print(f"          phonetic: {rule}")
        for rule in dialect.prosodic_rules:
            print(f"          prosodic: {rule}")
    print(f"Note: {NOTE}")
    print(
        "Target set: nine languages (en/es-CO/es-419/es-ES, pt, fr, de, ru, ja, zh, ar); "
        "optional later native-bank preset: it."
    )
    print(
        'Example: vowel-crypt render --bank bank.json --dialect es-CO '
        '--text "Hola, mundo?" --seed 7 --out out.wav'
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    bank = load_bank(args.bank)
    summary = {
        "ok": True,
        "name": bank.name,
        "version": bank.version,
        "path": str(bank.path),
        "unit_count": len(bank.units),
        "labels": [f"{frm}->{to}" for frm, to in bank.labels()],
        "dialect": bank.dialect_metadata,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    print(f"Bank OK: {bank.name}")
    print(f"  version: {bank.version}")
    print(f"  path: {bank.path}")
    print(f"  units: {len(bank.units)}")
    print(f"  labels: {', '.join(summary['labels'])}")
    if bank.dialect_metadata is not None:
        print(f"  dialect metadata: {json.dumps(bank.dialect_metadata, ensure_ascii=False)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "render":
            return _cmd_render(args)
        if args.command == "dialects":
            return _cmd_dialects(args)
        if args.command == "validate":
            return _cmd_validate(args)
        parser.error(f"unknown command {args.command!r}")
    except (BankValidationError, TextError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (RenderError, VowelCryptError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
