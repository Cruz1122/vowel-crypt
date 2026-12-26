"""Minimal MCP (Model Context Protocol) stdio server for Vowel Crypt.

Exposes render, dialects and validate as MCP tools using newline-delimited
JSON-RPC 2.0. Standard library only; stdout carries protocol messages
exclusively.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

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
)
from .errors import BankValidationError, RenderError, TextError, VowelCryptError
from .synth import render

SERVER_NAME = "vowel-crypt"
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")

TOOLS: list[dict[str, Any]] = [
    {
        "name": "render",
        "description": (
            "Render deterministic speech-like mumbling as a mono 16-bit PCM WAV from a "
            "validated v1 vowel bank, with optional timing JSON."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "bank": {"type": "string", "description": "Path to a v1 bank JSON file."},
                "dialect": {
                    "type": "string",
                    "description": "Stylized dialect preset or alias (en, es-CO, es-419, es-ES, pt, fr, de, ru, ja, zh, ar, optional it).",
                },
                "text": {"type": "string", "description": "Text to mumble; vowels shape the utterance and punctuation shapes cadence."},
                "seed": {"type": "integer", "minimum": 0, "description": "Deterministic seed (default 0)."},
                "out": {"type": "string", "description": "Output WAV path."},
                "timings": {"type": "string", "description": "Optional output JSON path for timings and metadata."},
            },
            "required": ["bank", "dialect", "text", "out"],
            "additionalProperties": False,
        },
    },
    {
        "name": "dialects",
        "description": "List supported stylized dialect presets with their phonetic and prosodic rules.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "json": {
                    "type": "boolean",
                    "description": "When true, return the catalogue as JSON.",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "validate",
        "description": "Validate a v1 vowel bank JSON file and all referenced audio spans.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bank": {"type": "string", "description": "Path to a v1 bank JSON file."}
            },
            "required": ["bank"],
            "additionalProperties": False,
        },
    },
]


class ToolArgumentError(ValueError):
    """Raised when MCP tool arguments are missing or malformed."""


def _string_arg(arguments: dict[str, Any], name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ToolArgumentError(f"'{name}' must be a non-empty string")
    return value


def _optional_string_arg(arguments: dict[str, Any], name: str) -> str | None:
    value = arguments.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ToolArgumentError(f"'{name}' must be a non-empty string")
    return value


def _int_arg(arguments: dict[str, Any], name: str, default: int = 0) -> int:
    if name not in arguments:
        return default
    value = arguments.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ToolArgumentError(f"'{name}' must be a non-negative integer")
    return value


def _bool_arg(arguments: dict[str, Any], name: str, default: bool = False) -> bool:
    if name not in arguments:
        return default
    value = arguments.get(name)
    if not isinstance(value, bool):
        raise ToolArgumentError(f"'{name}' must be a boolean")
    return value


def _write_atomic(path: Path, writer: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".vowel-crypt-", suffix=path.suffix or ".tmp", dir=str(path.parent))
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        writer(temp_path)
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _tool_render(arguments: dict[str, Any]) -> str:
    bank_path = Path(_string_arg(arguments, "bank")).expanduser()
    dialect = _string_arg(arguments, "dialect")
    text = _string_arg(arguments, "text")
    seed = _int_arg(arguments, "seed")
    out_path = Path(_string_arg(arguments, "out")).expanduser()
    timings_value = _optional_string_arg(arguments, "timings")
    timings_path = Path(timings_value).expanduser() if timings_value is not None else None

    targets = [out_path] if timings_path is None else [out_path, timings_path]
    resolved_targets = [target.resolve() for target in targets]
    if len(set(resolved_targets)) != len(resolved_targets):
        raise RenderError("--timings and --out must point to different paths")
    for target in targets:
        if target.is_dir():
            raise RenderError(f"output path is a directory, expected a regular file: '{target}'")

    bank = load_bank(bank_path)
    input_paths = {bank.path, *(unit.path for unit in bank.units)}
    for target, resolved in zip(targets, resolved_targets):
        if resolved in input_paths:
            raise RenderError(f"refusing to overwrite a bank input: '{target}'")

    result = render(bank, text, dialect, seed=seed)
    _write_atomic(out_path, lambda path: write_wav(path, result.samples, result.metadata["sample_rate"]))
    if timings_path is not None:
        timing_text = (
            json.dumps(result.metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        _write_atomic(timings_path, lambda path: path.write_text(timing_text, encoding="utf-8"))

    return json.dumps(
        {
            "frames": result.metadata["frames"],
            "duration_seconds": result.metadata["duration_seconds"],
            "dialect": result.metadata["dialect"],
            "seed": seed,
            "out": str(out_path),
            "timings": str(timings_path) if timings_path is not None else None,
        },
        ensure_ascii=False,
        indent=2,
    )


def _tool_dialects(arguments: dict[str, Any]) -> str:
    as_json = _bool_arg(arguments, "json")
    if as_json:
        payload = {
            "dialects": [DIALECTS[code].to_dict() for code in DIALECT_CODES],
            "note": NOTE,
            "target_language_count": TARGET_LANGUAGE_COUNT,
            "target_dialects": list(TARGET_DIALECT_CODES),
            "optional_dialects": list(OPTIONAL_DIALECT_CODES),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)
    lines = ["Supported stylized language/dialect presets:"]
    for code in DIALECT_CODES:
        dialect = DIALECTS[code]
        optional = " [optional extra]" if dialect.optional else ""
        lines.append(f"{code}: {dialect.label}{optional}")
        lines.append(f"  {dialect.description}")
    lines.append(f"Note: {NOTE}")
    return "\n".join(lines)


def _tool_validate(arguments: dict[str, Any]) -> str:
    bank_path = Path(_string_arg(arguments, "bank")).expanduser()
    bank = load_bank(bank_path)
    summary = {
        "ok": True,
        "name": bank.name,
        "version": bank.version,
        "path": str(bank.path),
        "unit_count": len(bank.units),
        "labels": [f"{frm}->{to}" for frm, to in bank.labels()],
        "dialect": bank.dialect_metadata,
    }
    return json.dumps(summary, ensure_ascii=False, indent=2)


TOOL_HANDLERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "render": _tool_render,
    "dialects": _tool_dialects,
    "validate": _tool_validate,
}


def _error_response(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def _success_response(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _handle_request(message: dict[str, Any]) -> dict[str, Any] | None:
    if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        if "id" not in message:
            return None
        return _error_response(message.get("id"), -32600, "Invalid Request")
    request_id = message.get("id")
    method = message["method"]
    params = message.get("params") or {}
    if not isinstance(params, dict):
        if request_id is None:
            return None
        return _error_response(request_id, -32602, "Invalid params")

    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else "2024-11-05"
        return _success_response(
            request_id,
            {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": __version__},
                "instructions": (
                    "Deterministic mumbling generator: validate a vowel bank, inspect dialect "
                    "presets, and render speech-like WAV plus optional timing JSON."
                ),
            },
        )
    if request_id is None:
        return None
    if method == "ping":
        return _success_response(request_id, {})
    if method == "tools/list":
        return _success_response(request_id, {"tools": TOOLS})
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or name not in TOOL_HANDLERS:
            return _error_response(request_id, -32602, f"Unknown tool: {name!r}")
        if not isinstance(arguments, dict):
            return _error_response(request_id, -32602, "Tool arguments must be an object")
        try:
            text = TOOL_HANDLERS[name](arguments)
            is_error = False
        except (
            ToolArgumentError,
            BankValidationError,
            RenderError,
            TextError,
            VowelCryptError,
            OSError,
            ValueError,
        ) as exc:
            text = f"error: {exc}"
            is_error = True
        return _success_response(
            request_id,
            {"content": [{"type": "text", "text": text}], "isError": is_error},
        )
    return _error_response(request_id, -32601, f"Method not found: {method}")


def _write_message(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def serve(stdin=None, stdout=None) -> int:
    """Serve newline-delimited JSON-RPC messages until EOF."""
    input_stream = stdin if stdin is not None else sys.stdin
    output_stream = stdout if stdout is not None else sys.stdout
    global _write_message

    def write(message: dict[str, Any]) -> None:
        output_stream.write(json.dumps(message, ensure_ascii=False) + "\n")
        output_stream.flush()

    original_writer = _write_message
    _write_message = write
    try:
        for line in input_stream:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                write(_error_response(None, -32700, f"Parse error: {exc}"))
                continue
            if not isinstance(message, dict):
                write(_error_response(None, -32600, "Invalid Request"))
                continue
            response = _handle_request(message)
            if response is not None:
                write(response)
    finally:
        _write_message = original_writer
    return 0


def main() -> int:
    return serve()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
