"""Regression tests for the additive language and native-script expansion."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from vowel_crypt.bank import load_bank
from vowel_crypt.dialects import DIALECTS, DIALECT_CODES, get_dialect
from vowel_crypt.errors import TextError
from vowel_crypt.synth import render
from vowel_crypt.text import Pause, Word, parse_text, word_clusters

TARGET_CODES = frozenset(
    {"en", "es-CO", "es-419", "es-ES", "pt", "fr", "de", "ru", "ja", "zh", "ar"}
)
OPTIONAL_CODES = frozenset({"it"})
ALL_CODES = TARGET_CODES | OPTIONAL_CODES

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_BANK = REPO_ROOT / "examples" / "reference-bank" / "bank.json"

# Captured from the 0.1.0 renderer: EN and ES output must remain byte-identical.
UNCHANGED_DIGESTS = {
    "en": (
        "f4c7721bc9bed2edeaec7f4bee68159effab17166fbca6869faedaf0b56099b7",
        "e201a09524b09473178f668b906e6c894353ec793f259f5ee8ac4bc553601a50",
    ),
    "es-CO": (
        "da7e9be1a33478ee6f627c7b53616c9b38dc370a585ff677969e2b2f8c7f092b",
        "a77c824a358c961b9d2cb033c7c9e6acf94df7ddab7e0aff3e26de23b52f5640",
    ),
    "es-419": (
        "4623a8c53d11f4b3c74e71ed4c86f1bef6405bc92f8837209e4c4d4561237818",
        "8da8a57f2a41585d2136aa3e47896ec6ea04388c77555d62c1322082352b9003",
    ),
    "es-ES": (
        "29f177f101c7a8c0eee90589a301e283696f3b07167741d3f97f7abfadc41300",
        "faec988a28a833a873599416bb4484b3ad63d162932e79e5fc4d7c360476688c",
    ),
}


def run_cli(args, env=None, timeout=90):
    import os

    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, "-m", "vowel_crypt", *args],
        env=full_env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_canonical_dialect_catalogue_and_optional_italian():
    assert set(DIALECTS) == ALL_CODES
    assert set(DIALECT_CODES) == ALL_CODES
    assert DIALECTS["it"].optional is True
    for code in TARGET_CODES:
        assert DIALECTS[code].optional is False
    # Nine target languages are represented by seven new codes plus the four
    # existing Spanish/English dialect presets.
    assert len(TARGET_CODES) == 11
    # Italian is exposed but explicitly outside the nine-language target set.
    assert "optional" in DIALECTS["it"].label.lower() or "optional" in DIALECTS["it"].description.lower()


@pytest.mark.parametrize(
    "alias, canonical",
    [
        ("pt-BR", "pt"),
        ("pt_BR", "pt"),
        ("fr-FR", "fr"),
        ("de-DE", "de"),
        ("ru-RU", "ru"),
        ("ja-JP", "ja"),
        ("zh-CN", "zh"),
        ("zh-Hans", "zh"),
        ("cmn", "zh"),
        ("ar-SA", "ar"),
        ("it-IT", "it"),
        ("en-US", "en"),
        ("es", "es-419"),
    ],
)
def test_dialect_aliases_resolve_to_canonical_codes(alias, canonical):
    assert get_dialect(alias).code == canonical


def test_unknown_dialect_code_is_rejected_with_choices():
    with pytest.raises(ValueError) as excinfo:
        get_dialect("xx")
    message = str(excinfo.value)
    assert "es-CO" in message
    assert "pt" in message


def test_new_language_orthographic_profiles():
    pt = lambda word: tuple(c.vowels for c in word_clusters(word, get_dialect("pt")))
    fr = lambda word: tuple(c.vowels for c in word_clusters(word, get_dialect("fr")))
    de = lambda word: tuple(c.vowels for c in word_clusters(word, get_dialect("de")))
    it = lambda word: tuple(c.vowels for c in word_clusters(word, get_dialect("it")))
    ru = lambda word: tuple(c.vowels for c in word_clusters(word, get_dialect("ru")))
    ja = lambda word: tuple(c.vowels for c in word_clusters(word, get_dialect("ja")))
    zh = lambda word: tuple(c.vowels for c in word_clusters(word, get_dialect("zh")))
    ar = lambda word: tuple(c.vowels for c in word_clusters(word, get_dialect("ar")))

    # Portuguese final reduction and silent u in que.
    assert pt("cidade") == (("i",), ("a",), ("i",))
    assert pt("mundo") == (("u",), ("u",))
    assert pt("que") == (("i",),)
    assert pt("quero") == (("e",), ("u",))
    # French silent final e/es/ent and always-vowel y.
    assert fr("le") == (("e",),)
    assert fr("parles") == (("a",),)
    assert fr("parlent") == (("a",),)
    assert fr("maison") == (("a", "i"), ("o",))
    assert fr("y") == (("i",),)
    # German umlaut mapping and ie collapse.
    assert de("Mädchen") == (("e",), ("e",))
    assert de("über") == (("i",), ("e",))
    assert de("Liebe") == (("i",), ("e",))
    # Italian keeps all written vowels.
    assert it("amore") == (("a",), ("o",), ("e",))
    # Romanized fallbacks for the native-script languages.
    assert ru("privet") == (("i",), ("e",))
    assert ru("dobry") == (("o",), ("i",))
    assert ja("konnichiwa") == (("o",), ("i",), ("i",), ("a",))
    assert zh("nǐ") == (("i",),)
    assert ar("marhaba") == (("a",), ("a",), ("a",))


def test_fullwidth_and_arabic_punctuation_parse():
    parsed = parse_text("Hola，mundo！Otra frase？", get_dialect("es-CO"))
    assert [s.kind for s in parsed.sentences] == ["exclamation", "question"]
    kinds = [type(t).__name__ for t in parsed.sentences[0].tokens]
    assert kinds == ["Word", "Pause", "Word"]

    parsed = parse_text("Hola، mundo؟", get_dialect("es-CO"))
    assert [s.kind for s in parsed.sentences] == ["question"]
    assert any(isinstance(t, Pause) for t in parsed.sentences[0].tokens)
    assert all(isinstance(t, Word) for t in parsed.sentences[0].tokens if not isinstance(t, Pause))


def test_unchanged_en_and_es_rendering_digests():
    bank = load_bank(REFERENCE_BANK)
    for code, (samples_digest, metadata_digest) in UNCHANGED_DIGESTS.items():
        result = render(bank, "Hola, mundo?", code, seed=7)
        assert hashlib.sha256(result.samples.tobytes()).hexdigest() == samples_digest
        payload = json.dumps(result.metadata, sort_keys=True).encode("utf-8")
        assert hashlib.sha256(payload).hexdigest() == metadata_digest


def test_all_dialects_have_distinct_stylized_prosody(full_bank):
    signatures = {
        code: json.dumps(dialect.to_dict(), sort_keys=True)
        for code, dialect in DIALECTS.items()
    }
    assert len(set(signatures.values())) == len(DIALECTS)
    bank = load_bank(full_bank)
    rendered = {
        code: render(bank, "hola", code, seed=7).samples.tobytes()
        for code in DIALECTS
    }
    assert len(set(rendered.values())) == len(DIALECTS)
    for dialect in DIALECTS.values():
        assert "stylized" in dialect.note.lower()
        assert "not" in dialect.note.lower()
        assert dialect.phonetic_rules
        assert dialect.prosodic_rules


def test_italian_optional_is_not_counted_in_target_catalogue():
    proc = run_cli(["dialects"])
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    for code in ALL_CODES:
        assert code in out
    assert "optional" in out.lower()
    assert "nine" in out.lower()
    payload = json.loads(run_cli(["dialects", "--json"]).stdout)
    assert {entry["code"] for entry in payload["dialects"]} == ALL_CODES
    assert payload.get("optional_dialects") == ["it"] or "it" not in payload.get("target_dialects", [])
    entries = {entry["code"]: entry for entry in payload["dialects"]}
    assert entries["it"].get("optional") is True


def test_cli_rejects_invalid_dialect_choice():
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
    assert "es-CO" in proc.stderr or "unknown dialect" in proc.stderr.lower()


def test_cli_version_is_0_2_0():
    proc = run_cli(["--version"])
    assert proc.returncode == 0, proc.stderr
    assert "0.2.0" in proc.stdout


@pytest.mark.parametrize(
    "code, text, sentence_kind",
    [
        ("ru", "Привет, мир?", "question"),
        ("ja", "こんにちは、せかい！", "exclamation"),
        ("zh", "你好，世界！", "exclamation"),
        ("ar", "مرحبا، بالعالم؟", "question"),
    ],
)
def test_native_script_render_via_cli(full_bank, tmp_path, code, text, sentence_kind):
    out = tmp_path / f"{code}.wav"
    timings = tmp_path / f"{code}.json"
    proc = run_cli(
        [
            "render",
            "--bank",
            str(full_bank),
            "--dialect",
            code,
            "--text",
            text,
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
    meta = json.loads(timings.read_text(encoding="utf-8"))
    assert meta["dialect"] == code
    assert meta["text"] == text
    assert meta["events"], "native-script phrase must not be silently dropped"
    assert meta["sentences"][0]["type"] == sentence_kind
    assert all(event["word_text"] for event in meta["events"])


def test_native_script_without_espeak_has_clear_diagnostic(full_bank, tmp_path):
    empty_path = tmp_path / "empty-bin"
    empty_path.mkdir()
    out = tmp_path / "missing.wav"
    proc = run_cli(
        [
            "render",
            "--bank",
            str(full_bank),
            "--dialect",
            "ru",
            "--text",
            "Привет",
            "--out",
            str(out),
        ],
        env={"PATH": str(empty_path), "VOWEL_CRYPT_ESPEAK_NG": ""},
    )
    assert proc.returncode != 0
    assert "espeak" in proc.stderr.lower()
    assert "not found" in proc.stderr.lower() or "install" in proc.stderr.lower()
    assert "traceback" not in proc.stderr.lower()
    assert not out.exists()


def test_invalid_and_unsupported_text_errors():
    with pytest.raises(TextError):
        parse_text("   \n", get_dialect("en"))
    with pytest.raises(TextError) as excinfo:
        parse_text("psst 123 !?", get_dialect("en"))
    assert "vowel" in str(excinfo.value).lower()
    with pytest.raises(TextError) as excinfo:
        parse_text("Привет", get_dialect("en"))
    message = str(excinfo.value).lower()
    assert "script" in message or "cyrillic" in message or "unsupported" in message
    with pytest.raises(TextError):
        parse_text("こんにちは", get_dialect("es-CO"))
