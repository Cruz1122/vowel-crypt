"""Bank format, containment, bounds, and sample validation tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from vowel_crypt.bank import Bank, BankValidationError, VOWELS, load_bank
from conftest import make_tone, write_test_wav


def write_bank(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def simple_unit(file: str = "rec.wav", start: float = 0.0, end: float = 0.2, frm="a", to="e"):
    return {"from": frm, "to": to, "file": file, "start": start, "end": end}


def make_audio(directory: Path, name: str = "rec.wav", **kwargs) -> Path:
    path = directory / name
    sample_rate = kwargs.pop("sample_rate", 22050)
    seconds = kwargs.pop("seconds", 0.5)
    samples = make_tone(220.0, 220.0, seconds, sample_rate)
    write_test_wav(path, samples, sample_rate, kwargs.pop("sampwidth", 2))
    return path


def test_load_bank_accepts_v1_and_keeps_units(tmp_path):
    bank_dir = tmp_path / "bank"
    make_audio(bank_dir)
    bank_path = write_bank(
        bank_dir / "bank.json",
        {
            "version": 1,
            "name": "Demo",
            "units": [simple_unit(), simple_unit(frm="a", to="a")],
        },
    )
    bank = load_bank(bank_path)
    assert isinstance(bank, Bank)
    assert bank.name == "Demo"
    assert bank.version == 1
    assert len(bank.units) == 2
    first = bank.units[0]
    assert (first.from_vowel, first.to_vowel) == ("a", "e")
    assert first.file == "rec.wav"
    assert Path(first.path).is_absolute()
    assert bank.units_for("a", "e") == (first,)
    assert bank.units_for("e", "a") == ()
    assert bank.has_transition("a", "e") is True
    assert bank.has_transition("e", "e") is False
    assert bank.dialect_metadata is None


def test_load_bank_accepts_optional_dialect_metadata(tmp_path):
    bank_dir = tmp_path / "bank"
    make_audio(bank_dir)
    meta = {"code": "es-CO", "notes": "recorded in Bogota", "speakers": 2}
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Demo", "dialect": meta, "units": [simple_unit()]},
    )
    bank = load_bank(bank_path)
    assert bank.dialect_metadata == meta

    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Demo", "dialect": "en", "units": [simple_unit()]},
    )
    assert load_bank(bank_path).dialect_metadata == "en"


def test_load_bank_accepts_native_unicode_and_spaces_path(tmp_path):
    base = tmp_path / "banco de vocales ñandú"
    audio_dir = base / "grabaciones"
    audio_dir.mkdir(parents=True)
    make_audio(audio_dir, "vocal á.wav")
    bank_path = write_bank(
        base / "banco.json",
        {"version": 1, "name": "Ñandú", "units": [simple_unit(file="grabaciones/vocal á.wav")]},
    )
    bank = load_bank(bank_path)
    assert bank.name == "Ñandú"
    assert bank.units[0].path == (audio_dir / "vocal á.wav").resolve()


def test_load_bank_accepts_nested_relative_file(tmp_path):
    bank_dir = tmp_path / "bank"
    make_audio(bank_dir / "sub" / "deeper", "vowel.wav")
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Nested", "units": [simple_unit(file="sub/deeper/vowel.wav")]},
    )
    assert load_bank(bank_path).units[0].file == "sub/deeper/vowel.wav"


@pytest.mark.parametrize(
    "payload, fragment",
    [
        ("{not json", "JSON"),
        ([], "object"),
        ({}, "version"),
        ({"version": 2, "name": "x", "units": []}, "version"),
        ({"version": "1", "name": "x", "units": []}, "version"),
        ({"version": True, "name": "x", "units": []}, "version"),
        ({"version": 1, "units": []}, "name"),
        ({"version": 1, "name": "", "units": []}, "name"),
        ({"version": 1, "name": "x"}, "units"),
        ({"version": 1, "name": "x", "units": {}}, "units"),
        ({"version": 1, "name": "x", "units": []}, "units"),
        ({"version": 1, "name": "x", "units": "nope"}, "units"),
        ({"version": 1, "name": "x", "dialect": 3, "units": [simple_unit()]}, "dialect"),
    ],
)
def test_load_bank_rejects_malformed_top_level(tmp_path, payload, fragment):
    bank_dir = tmp_path / "bank"
    make_audio(bank_dir)
    bank_path = write_bank(bank_dir / "bank.json", payload)
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    assert fragment.lower() in str(excinfo.value).lower()


def test_load_bank_reports_missing_bank_file(tmp_path):
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(tmp_path / "missing.json")
    assert "not found" in str(excinfo.value).lower()


def test_load_bank_rejects_directory_path(tmp_path):
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(tmp_path)
    assert "directory" in str(excinfo.value).lower()


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda u: u.pop("from"), "from"),
        (lambda u: u.pop("to"), "to"),
        (lambda u: u.pop("file"), "file"),
        (lambda u: u.pop("start"), "start"),
        (lambda u: u.pop("end"), "end"),
        (lambda u: u.update({"from": "x"}), "from"),
        (lambda u: u.update({"to": "A"}), "to"),
        (lambda u: u.update({"from": None}), "from"),
        (lambda u: u.update({"file": ""}), "file"),
        (lambda u: u.update({"file": 12}), "file"),
        (lambda u: u.update({"start": -0.1}), "start"),
        (lambda u: u.update({"start": "0.1"}), "start"),
        (lambda u: u.update({"start": True}), "start"),
        (lambda u: u.update({"end": "0.3"}), "end"),
        (lambda u: u.update({"end": 0.0}), "end"),
        (lambda u: u.update({"start": 0.2, "end": 0.2}), "end"),
        (lambda u: u.update({"start": 0.3, "end": 0.2}), "end"),
        (lambda u: u.update({"start": float("nan")}), "start"),
        (lambda u: u.update({"end": float("inf")}), "end"),
    ],
)
def test_load_bank_rejects_invalid_unit_fields(tmp_path, mutate, fragment):
    bank_dir = tmp_path / "bank"
    make_audio(bank_dir)
    unit = simple_unit(start=0.1, end=0.3)
    mutate(unit)
    payload = {"version": 1, "name": "Bad", "units": [unit]}
    bank_path = write_bank(bank_dir / "bank.json", payload)
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    message = str(excinfo.value)
    assert fragment.lower() in message.lower()
    # Validation messages should point at the offending unit.
    assert "unit" in message.lower() or "units[0]" in message.lower()


def test_load_bank_rejects_non_object_unit(tmp_path):
    bank_dir = tmp_path / "bank"
    make_audio(bank_dir)
    bank_path = write_bank(
        bank_dir / "bank.json", {"version": 1, "name": "Bad", "units": ["rec.wav"]}
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    assert "units[0]" in str(excinfo.value) or "unit" in str(excinfo.value).lower()


def test_load_bank_rejects_missing_audio_file(tmp_path):
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir(parents=True)
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Bad", "units": [simple_unit(file="missing.wav")]},
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    msg = str(excinfo.value)
    assert "missing.wav" in msg
    assert "not found" in msg.lower() or "exist" in msg.lower()


def test_load_bank_rejects_absolute_unit_path(tmp_path):
    bank_dir = tmp_path / "bank"
    audio = make_audio(tmp_path)
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Bad", "units": [simple_unit(file=str(audio))]},
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    msg = str(excinfo.value)
    assert "absolute" in msg.lower() or "contain" in msg.lower() or "outside" in msg.lower()


def test_load_bank_rejects_parent_traversal(tmp_path):
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir(parents=True)
    make_audio(tmp_path, "outside.wav")
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Bad", "units": [simple_unit(file="../outside.wav")]},
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    msg = str(excinfo.value)
    assert "outside" in msg.lower()
    assert "contain" in msg.lower() or "outside" in msg.lower()


def test_load_bank_rejects_symlink_escape(tmp_path):
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir(parents=True)
    outside = make_audio(tmp_path, "outside.wav")
    link = bank_dir / "link.wav"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available")
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Bad", "units": [simple_unit(file="link.wav")]},
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    msg = str(excinfo.value)
    assert "contain" in msg.lower() or "outside" in msg.lower()


def test_load_bank_rejects_url_like_file(tmp_path):
    bank_dir = tmp_path / "bank"
    bank_path = write_bank(
        bank_dir / "bank.json",
        {
            "version": 1,
            "name": "Bad",
            "units": [simple_unit(file="https://example.com/vowel.wav")],
        },
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    msg = str(excinfo.value)
    assert "contain" in msg.lower() or "outside" in msg.lower() or "url" in msg.lower()


def test_load_bank_rejects_segment_past_audio_end(tmp_path):
    bank_dir = tmp_path / "bank"
    make_audio(bank_dir, seconds=0.5)
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Bad", "units": [simple_unit(start=0.1, end=0.9)]},
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    msg = str(excinfo.value)
    assert "end" in msg.lower()
    assert "duration" in msg.lower() or "bounds" in msg.lower() or "0.5" in msg


def test_load_bank_rejects_too_short_segment(tmp_path):
    bank_dir = tmp_path / "bank"
    make_audio(bank_dir, seconds=0.5)
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Bad", "units": [simple_unit(start=0.1, end=0.105)]},
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    msg = str(excinfo.value)
    assert "short" in msg.lower() or "sample" in msg.lower()
    assert "0.01" in msg or "min" in msg.lower()


def test_load_bank_rejects_wav_with_too_few_frames(tmp_path):
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir(parents=True)
    samples = make_tone(220.0, 220.0, 0.0001, 8000)  # 1 frame
    write_test_wav(bank_dir / "tiny.wav", samples, sample_rate=8000)
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Bad", "units": [simple_unit(file="tiny.wav", start=0.0, end=0.0001)]},
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    msg = str(excinfo.value).lower()
    assert "short" in msg or "sample" in msg or "frame" in msg or "duration" in msg


def test_load_bank_rejects_bad_wav_headers(tmp_path):
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir(parents=True)
    (bank_dir / "bad.wav").write_bytes(b"not a wav file")
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Bad", "units": [simple_unit(file="bad.wav")]},
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    assert "wav" in str(excinfo.value).lower() or "audio" in str(excinfo.value).lower()


def test_load_bank_accepts_stereo_and_various_sample_rates(tmp_path):
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir(parents=True)
    # 22050 Hz stereo 16-bit
    mono = make_tone(220.0, 220.0, 0.4, 22050)
    stereo = mono[:, None] * 0.7
    write_test_wav(bank_dir / "stereo.wav", stereo, 22050, 2)
    # 8000 Hz mono 8-bit
    write_test_wav(bank_dir / "eight.wav", make_tone(220.0, 220.0, 0.4, 8000), 8000, 1)
    # 48000 Hz mono 24-bit
    write_test_wav(bank_dir / "three.wav", make_tone(220.0, 220.0, 0.4, 48000), 48000, 3)
    # 44100 Hz mono 32-bit
    write_test_wav(bank_dir / "four.wav", make_tone(220.0, 220.0, 0.4, 44100), 44100, 4)
    units = [
        simple_unit(file="stereo.wav", frm="a", to="a"),
        simple_unit(file="eight.wav", frm="e", to="e"),
        simple_unit(file="three.wav", frm="i", to="i"),
        simple_unit(file="four.wav", frm="o", to="o"),
    ]
    bank_path = write_bank(
        bank_dir / "bank.json", {"version": 1, "name": "Formats", "units": units}
    )
    bank = load_bank(bank_path)
    assert len(bank.units) == 4


def test_load_bank_rejects_more_than_two_channels(tmp_path):
    bank_dir = tmp_path / "bank"
    bank_dir.mkdir(parents=True)
    samples = make_tone(220.0, 220.0, 0.3, 22050)
    three = np_repeat(samples)
    write_test_wav(bank_dir / "three_ch.wav", three, 22050, 2)
    bank_path = write_bank(
        bank_dir / "bank.json",
        {"version": 1, "name": "Bad", "units": [simple_unit(file="three_ch.wav")]},
    )
    with pytest.raises(BankValidationError):
        load_bank(bank_path)


def np_repeat(samples):
    import numpy as np

    return np.stack([samples, samples, samples], axis=1)


def test_bank_validation_message_includes_unit_index(tmp_path):
    bank_dir = tmp_path / "bank"
    make_audio(bank_dir)
    good = simple_unit()
    bad = simple_unit(frm="z")
    bank_path = write_bank(
        bank_dir / "bank.json", {"version": 1, "name": "Bad", "units": [good, bad]}
    )
    with pytest.raises(BankValidationError) as excinfo:
        load_bank(bank_path)
    assert "units[1]" in str(excinfo.value)


def test_vowel_constants():
    assert VOWELS == ("a", "e", "i", "o", "u")
