"""End-to-end CLI contract tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import make_tone, read_test_wav, write_test_wav


def run_cli(args, cwd=None, env=None, timeout=60):
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, "-m", "vowel_crypt", *args],
        cwd=str(cwd) if cwd else None,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_dialects_lists_all_codes_and_note():
    proc = run_cli(["dialects"])
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    for code in ("en", "es-CO", "es-419", "es-ES", "pt", "fr", "de", "ru", "ja", "zh", "ar", "it"):
        assert code in out
    assert "stylized" in out.lower() or "not" in out.lower()
    assert "accent" in out.lower()
    assert "optional" in out.lower()
    assert "nine" in out.lower()


def test_dialects_json_output():
    proc = run_cli(["dialects", "--json"])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert "dialects" in payload and "note" in payload
    entries = {item["code"]: item for item in payload["dialects"]}
    assert set(entries) == {
        "en",
        "es-CO",
        "es-419",
        "es-ES",
        "pt",
        "fr",
        "de",
        "ru",
        "ja",
        "zh",
        "ar",
        "it",
    }
    for code, entry in entries.items():
        assert entry["label"]
        assert entry["description"]
        assert entry["phonetic_rules"]
        assert entry["prosodic_rules"]
    assert "stylized" in payload["note"].lower()
    # Parameters are distinct between dialects.
    signatures = {
        json.dumps({k: v for k, v in e.items() if k not in ("code", "label")}, sort_keys=True)
        for e in entries.values()
    }
    assert len(signatures) == len(entries)
    assert entries["it"].get("optional") is True
    assert payload.get("optional_dialects") == ["it"]


def test_render_command_writes_wav_and_timings(full_bank, tmp_path):
    out = tmp_path / "out" / "line.wav"
    timings = tmp_path / "meta" / "line.json"
    proc = run_cli(
        [
            "render",
            "--bank",
            str(full_bank),
            "--dialect",
            "es-CO",
            "--text",
            "¿Hola, mundo?",
            "--seed",
            "7",
            "--out",
            str(out),
            "--timings",
            str(timings),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    samples, rate, channels, width = read_test_wav(out)
    assert rate == 44100
    assert channels == 1
    assert width == 2
    assert samples.size > 0
    meta = json.loads(timings.read_text(encoding="utf-8"))
    assert meta["seed"] == 7
    assert meta["dialect"] == "es-CO"
    assert meta["text"] == "¿Hola, mundo?"
    assert meta["sample_rate"] == 44100
    assert meta["duration_seconds"] == pytest.approx(samples.size / 44100, abs=1e-6)
    assert len(meta["sentences"]) == 1
    assert meta["sentences"][0]["type"] == "question"
    assert len(meta["events"]) == 4
    assert "rendered" in proc.stdout.lower()
    assert str(out.name) in proc.stdout or str(out) in proc.stdout


def test_render_identical_bytes_with_same_seed(full_bank, tmp_path):
    out1 = tmp_path / "a.wav"
    out2 = tmp_path / "b.wav"
    t1 = tmp_path / "a.json"
    t2 = tmp_path / "b.json"
    base = [
        "render",
        "--bank",
        str(full_bank),
        "--dialect",
        "es-419",
        "--text",
        "Hola, ¿qué tal? ¡Bien!",
        "--seed",
        "7",
    ]
    p1 = run_cli(base + ["--out", str(out1), "--timings", str(t1)])
    p2 = run_cli(base + ["--out", str(out2), "--timings", str(t2)])
    assert p1.returncode == 0, p1.stderr
    assert p2.returncode == 0, p2.stderr
    assert out1.read_bytes() == out2.read_bytes()
    assert json.loads(t1.read_text()) == json.loads(t2.read_text())


def test_render_different_seed_changes_audio(full_bank, tmp_path):
    out7 = tmp_path / "s7.wav"
    out8 = tmp_path / "s8.wav"
    common = [
        "render",
        "--bank",
        str(full_bank),
        "--dialect",
        "en",
        "--text",
        "hola",
        "--out",
    ]
    assert run_cli(common + [str(out7), "--seed", "7"]).returncode == 0
    assert run_cli(common + [str(out8), "--seed", "8"]).returncode == 0
    assert out7.read_bytes() != out8.read_bytes()


def test_native_bank_path_with_spaces_unicode_and_tilde(tmp_path):
    home = tmp_path / "home"
    bank_dir = home / "Mi banco ñandú"
    rec_dir = bank_dir / "grabaciones"
    rec_dir.mkdir(parents=True)
    body = make_tone(220.0, 220.0, 0.25, 22050)
    padded = np.concatenate([np.zeros(500), body, np.zeros(500)])
    write_test_wav(rec_dir / "vocal á.wav", padded, 22050, 2)
    bank = {
        "version": 1,
        "name": "Banco Ñ",
        "dialect": {"code": "es-CO", "notes": "banco de prueba"},
        "units": [
            {
                "from": "a",
                "to": "a",
                "file": "grabaciones/vocal á.wav",
                "start": 0.0,
                "end": 0.25,
            }
        ],
    }
    (bank_dir / "banco.json").write_text(
        json.dumps(bank, ensure_ascii=False), encoding="utf-8"
    )
    out = tmp_path / "salida con espacios" / "voz.wav"
    timings = tmp_path / "salida con espacios" / "voz.json"
    proc = run_cli(
        [
            "render",
            "--bank",
            "~/Mi banco ñandú/banco.json",
            "--dialect",
            "es-CO",
            "--text",
            "a",
            "--seed",
            "7",
            "--out",
            str(out),
            "--timings",
            str(timings),
        ],
        cwd=tmp_path,
        env={"HOME": str(home)},
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    meta = json.loads(timings.read_text(encoding="utf-8"))
    assert meta["bank"]["name"] == "Banco Ñ"
    assert meta["bank"]["dialect"]["code"] == "es-CO"


def test_relative_bank_and_output_paths(tmp_path):
    bank_dir = tmp_path / "relative"
    rec_dir = bank_dir / "rec"
    rec_dir.mkdir(parents=True)
    write_test_wav(rec_dir / "a.wav", make_tone(220.0, 220.0, 0.2, 22050), 22050, 2)
    (bank_dir / "bank.json").write_text(
        json.dumps(
            {
                "version": 1,
                "name": "Rel",
                "units": [
                    {"from": "a", "to": "a", "file": "rec/a.wav", "start": 0.0, "end": 0.2}
                ],
            }
        ),
        encoding="utf-8",
    )
    proc = run_cli(
        [
            "render",
            "--bank",
            "bank.json",
            "--dialect",
            "en",
            "--text",
            "a",
            "--seed",
            "1",
            "--out",
            "out.wav",
        ],
        cwd=bank_dir,
    )
    assert proc.returncode == 0, proc.stderr
    assert (bank_dir / "out.wav").exists()


def test_validate_command(tmp_path):
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    write_test_wav(bank_dir / "a.wav", make_tone(220.0, 220.0, 0.2, 22050), 22050, 2)
    bank_path = bank_dir / "bank.json"
    bank_path.write_text(
        json.dumps(
            {
                "version": 1,
                "name": "Valid Name",
                "units": [
                    {"from": "a", "to": "a", "file": "a.wav", "start": 0.0, "end": 0.2}
                ],
            }
        ),
        encoding="utf-8",
    )
    proc = run_cli(["validate", "--bank", str(bank_path)])
    assert proc.returncode == 0, proc.stderr
    assert "Valid Name" in proc.stdout
    assert "ok" in proc.stdout.lower()


def test_missing_bank_error_is_helpful(tmp_path):
    proc = run_cli(
        [
            "render",
            "--bank",
            str(tmp_path / "nope.json"),
            "--dialect",
            "en",
            "--text",
            "a",
            "--seed",
            "7",
            "--out",
            str(tmp_path / "out.wav"),
        ]
    )
    assert proc.returncode != 0
    assert "nope.json" in proc.stderr
    assert "not found" in proc.stderr.lower()
    assert not (tmp_path / "out.wav").exists()


def test_bank_traversal_error_is_helpful(tmp_path):
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir()
    write_test_wav(tmp_path / "outside.wav", make_tone(220.0, 220.0, 0.2, 22050), 22050, 2)
    bank_path = bank_dir / "bank.json"
    bank_path.write_text(
        json.dumps(
            {
                "version": 1,
                "name": "Evil",
                "units": [
                    {
                        "from": "a",
                        "to": "a",
                        "file": "../outside.wav",
                        "start": 0.0,
                        "end": 0.2,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    proc = run_cli(
        [
            "render",
            "--bank",
            str(bank_path),
            "--dialect",
            "en",
            "--text",
            "a",
            "--out",
            str(tmp_path / "out.wav"),
        ]
    )
    assert proc.returncode != 0
    assert "outside" in proc.stderr.lower()
    assert "traceback" not in proc.stderr.lower()


def test_invalid_dialect_rejected():
    proc = run_cli(
        [
            "render",
            "--bank",
            "whatever.json",
            "--dialect",
            "xx",
            "--text",
            "a",
            "--out",
            "out.wav",
        ]
    )
    assert proc.returncode == 2
    assert "es-CO" in proc.stderr or "invalid choice" in proc.stderr.lower() or "unknown dialect" in proc.stderr.lower()


def test_text_without_vowels_errors(full_bank, tmp_path):
    proc = run_cli(
        [
            "render",
            "--bank",
            str(full_bank),
            "--dialect",
            "en",
            "--text",
            "psst 123",
            "--out",
            str(tmp_path / "out.wav"),
        ]
    )
    assert proc.returncode != 0
    assert "vowel" in proc.stderr.lower()
    assert not (tmp_path / "out.wav").exists()


def test_console_script_entry_point(full_bank, tmp_path):
    script = Path(sys.executable).with_name("vowel-crypt")
    if not script.exists():
        pytest.skip("vowel-crypt console script not installed in this interpreter")
    out = tmp_path / "console.wav"
    proc = subprocess.run(
        [
            str(script),
            "render",
            "--bank",
            str(full_bank),
            "--dialect",
            "en",
            "--text",
            "hola",
            "--seed",
            "7",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()


def test_help_documents_contract():
    proc = run_cli(["render", "--help"])
    assert proc.returncode == 0
    for option in ("--bank", "--dialect", "--text", "--seed", "--out", "--timings"):
        assert option in proc.stdout


@pytest.mark.parametrize('target', ['source-recording', 'bank-manifest'])
def test_render_preserves_bank_inputs(full_bank, tmp_path, target):
    label = json.loads(full_bank.read_text(encoding='utf-8'))['units'][0]
    recording = full_bank.parent / label['file']
    before = full_bank.read_bytes(), recording.read_bytes()
    out = tmp_path / 'render.wav'
    arguments = ['render', '--bank', str(full_bank), '--dialect', 'es-CO', '--text', 'Hola', '--out']
    if target == 'source-recording':
        arguments.append(str(recording))
    else:
        arguments.extend([str(out), '--timings', str(full_bank)])
    process = run_cli(arguments)
    assert process.returncode != 0, 'render must protect its input files'
    assert before == (full_bank.read_bytes(), recording.read_bytes())
    assert not out.exists()
