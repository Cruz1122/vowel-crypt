"""MCP stdio contract tests for Vowel Crypt."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"


def run_mcp(messages):
    payload = "".join(json.dumps(message) + "\n" for message in messages)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "vowel_crypt.mcp"],
        input=payload,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def parse_responses(proc):
    assert proc.returncode == 0, proc.stderr
    responses = {}
    for line in proc.stdout.splitlines():
        if line.strip():
            message = json.loads(line)
            if "id" in message:
                responses[message["id"]] = message
    return responses


def test_initialize_lists_tools_and_runs_render_dialects_validate(full_bank, tmp_path):
    out = tmp_path / "mumbled.wav"
    timings = tmp_path / "mumbled.json"
    proc = run_mcp(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "render",
                    "arguments": {
                        "bank": str(full_bank),
                        "dialect": "es-CO",
                        "text": "Hola, mundo?",
                        "seed": 7,
                        "out": str(out),
                        "timings": str(timings),
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "dialects", "arguments": {"json": True}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "validate", "arguments": {"bank": str(full_bank)}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "render", "arguments": {"bank": str(full_bank)}},
            },
        ]
    )
    responses = parse_responses(proc)

    init = responses[1]["result"]
    assert init["protocolVersion"] == "2024-11-05"
    assert init["serverInfo"]["name"] == "vowel-crypt"
    assert "tools" in init["capabilities"]

    tools = {tool["name"]: tool for tool in responses[2]["result"]["tools"]}
    assert {"render", "dialects", "validate"}.issubset(tools)
    assert "inputSchema" in tools["render"]

    render_result = responses[3]["result"]
    assert render_result["isError"] is False
    assert out.is_file()
    assert timings.is_file()
    assert json.loads(timings.read_text(encoding="utf-8"))["dialect"] == "es-CO"

    dialects_result = responses[4]["result"]
    assert dialects_result["isError"] is False
    dialects_payload = json.loads(dialects_result["content"][0]["text"])
    assert dialects_payload["target_language_count"] == 9

    validate_result = responses[5]["result"]
    assert validate_result["isError"] is False
    assert json.loads(validate_result["content"][0]["text"])["ok"] is True

    assert responses[6]["result"]["isError"] is True
    assert responses[6]["result"]["content"]


def test_protocol_errors_leave_stdout_json_only():
    proc = run_mcp(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "unknown/method"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
        ]
    )
    responses = parse_responses(proc)
    assert responses[1]["error"]["code"] == -32601
    assert "error" in responses[2]
