"""Unit tests for eSpeak NG grapheme-to-IPA batching and vowel projection."""

from __future__ import annotations

import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

import vowel_crypt.g2p as g2p
import vowel_crypt.text as text_module
from vowel_crypt.dialects import get_dialect
from vowel_crypt.errors import TextError
from vowel_crypt.text import Word, parse_text


def test_ipa_projection_maps_vowels_into_five_classes():
    assert g2p.project_ipa_vowel_clusters("prʲivʲˈet") == (("i",), ("e",))
    assert g2p.project_ipa_vowel_clusters("niɜχˈɑ‍u2") == (("i", "e"), ("a", "u"))
    assert g2p.project_ipa_vowel_clusters("mrħbˈaː") == (("a",),)
    assert g2p.project_ipa_vowel_clusters("kˌo̞nnit‍ɕˈihä") == (
        ("o",),
        ("i",),
        ("i",),
        ("a",),
    )
    assert g2p.project_ipa_vowel_clusters("nnn") == ()
    assert g2p.project_ipa_vowel_clusters("") == ()


def test_espeak_is_batched_once_deduped_and_bounded(monkeypatch):
    calls = []

    def fake_which(name):
        return "/fake/bin/espeak-ng" if name == "espeak-ng" else None

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        lines = kwargs["input"].splitlines()
        return SimpleNamespace(returncode=0, stdout="\n".join(["a"] * len(lines)) + "\n", stderr="")

    monkeypatch.setattr(g2p.shutil, "which", fake_which)
    monkeypatch.setattr(g2p.subprocess, "run", fake_run)

    parsed = parse_text("Привет Привет мир", get_dialect("ru"))
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] == "/fake/bin/espeak-ng"
    assert "ru" in args
    assert "Привет" not in " ".join(args)  # text travels through stdin, not argv
    assert kwargs["input"].splitlines() == ["Привет", "мир"]
    assert kwargs["timeout"] == g2p.ESPEAK_TIMEOUT_SECONDS
    assert kwargs["timeout"] > 0
    assert kwargs.get("shell", False) is False
    word_tokens = [t for t in parsed.sentences[0].tokens if hasattr(t, "clusters")]
    assert len(word_tokens) == 3
    assert all(tuple(t.clusters[0].vowels) == ("a",) for t in word_tokens)


def test_romanized_fallback_never_spawns_espeak(monkeypatch):
    def fail_run(*args, **kwargs):
        raise AssertionError("eSpeak must not run for Romanized input")

    monkeypatch.setattr(g2p.shutil, "which", lambda name: None)
    monkeypatch.setattr(g2p.subprocess, "run", fail_run)
    for code, text in (
        ("ru", "privet mir"),
        ("ja", "konnichiwa sekai"),
        ("zh", "ni hao shijie"),
        ("ar", "marhaba bilalam"),
    ):
        parsed = parse_text(text, get_dialect(code))
        assert parsed.sentences
        words = [token for token in parsed.sentences[0].tokens if isinstance(token, Word)]
        assert words and all(token.clusters for token in words)


def test_missing_espeak_has_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("VOWEL_CRYPT_ESPEAK_NG", raising=False)
    monkeypatch.setattr(g2p.shutil, "which", lambda name: None)
    with pytest.raises(TextError) as excinfo:
        parse_text("Привет", get_dialect("ru"))
    message = str(excinfo.value).lower()
    assert "espeak" in message
    assert "not found" in message or "install" in message
    assert "romanized" in message or "latin" in message


def test_espeak_timeout_and_failure_are_bounded_errors(monkeypatch):
    monkeypatch.setattr(g2p.shutil, "which", lambda name: "/fake/espeak-ng")

    def timeout_run(args, **kwargs):
        assert kwargs["timeout"] == g2p.ESPEAK_TIMEOUT_SECONDS
        raise subprocess.TimeoutExpired(cmd=args, timeout=kwargs["timeout"])

    monkeypatch.setattr(g2p.subprocess, "run", timeout_run)
    with pytest.raises(TextError) as excinfo:
        parse_text("Привет", get_dialect("ru"))
    assert "timed out" in str(excinfo.value).lower()

    monkeypatch.setattr(
        g2p.subprocess,
        "run",
        lambda args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="boom"),
    )
    with pytest.raises(TextError) as excinfo:
        parse_text("Привет", get_dialect("ru"))
    message = str(excinfo.value).lower()
    assert "failed" in message or "exit" in message
    assert "boom" in message


def test_vowelless_utterance_is_not_silently_dropped(monkeypatch):
    monkeypatch.setattr(g2p.shutil, "which", lambda name: "/fake/espeak-ng")
    monkeypatch.setattr(
        g2p.subprocess,
        "run",
        lambda args, **kwargs: SimpleNamespace(returncode=0, stdout="nnn\n", stderr=""),
    )
    with pytest.raises(TextError) as excinfo:
        parse_text("Привет", get_dialect("ru"))
    message = str(excinfo.value).lower()
    assert "vowel" in message


def test_russian_consonant_only_clitic_contributes_zero_events(monkeypatch, full_bank):
    from vowel_crypt.bank import load_bank
    from vowel_crypt.synth import render

    mapping = {"Ты": "tˈy", "в": "v", "окне": "ʌknʲˈe"}

    def fake_espeak(words, voice, dialect_code):
        return [mapping[word] for word in words]

    monkeypatch.setattr(text_module, "espeak_ipa_lines", fake_espeak)
    bank = load_bank(full_bank)
    result = render(bank, "Ты в окне?", "ru", seed=7)
    word_texts = [event["word_text"] for event in result.metadata["events"]]
    assert "Ты" in word_texts and "окне" in word_texts
    assert "в" not in word_texts
    assert result.metadata["sentences"][0]["type"] == "question"

    with pytest.raises(TextError) as excinfo:
        parse_text("в в", get_dialect("ru"))
    assert "vowel" in str(excinfo.value).lower()


def test_arabic_unvowelled_phrase_uses_neutral_pulse_fallback(full_bank):
    from vowel_crypt.bank import load_bank
    from vowel_crypt.synth import render

    bank = load_bank(full_bank)
    result = render(bank, "هل سمعت الجرس؟", "ar", seed=7)
    meta = result.metadata
    assert meta["sentences"][0]["type"] == "question"
    assert set(meta["sentences"][0]["words"]) == {"هل", "سمعت", "الجرس"}
    fallback_events = [
        event for event in meta["events"] if event["word_text"] == "سمعت"
    ]
    assert fallback_events, "the vowelless Arabic token must be preserved"
    for event in fallback_events:
        assert event["kind"] == "fallback"
        assert event["approximation"] == "neutral_pulse"
        assert event["fallback"] is True
        assert event["from"] == "e" and event["to"] == "e"
        assert event["duration"] <= 0.08 + 1e-6
    assert result.samples.size > 0


def test_espeak_line_count_mismatch_is_an_error(monkeypatch):
    monkeypatch.setattr(g2p.shutil, "which", lambda name: "/fake/espeak-ng")
    monkeypatch.setattr(
        g2p.subprocess,
        "run",
        lambda args, **kwargs: SimpleNamespace(returncode=0, stdout="a\n", stderr=""),
    )
    with pytest.raises(TextError) as excinfo:
        parse_text("Привет мир", get_dialect("ru"))
    message = str(excinfo.value).lower()
    assert "line" in message


def test_japanese_kana_parsing_is_local_without_external_tools(monkeypatch):
    def fail_which(name):
        return None

    def fail_run(*args, **kwargs):
        raise AssertionError("kana-only Japanese must not spawn external tools")

    monkeypatch.setattr(g2p.shutil, "which", fail_which)
    monkeypatch.setattr(g2p.subprocess, "run", fail_run)
    monkeypatch.setattr(text_module, "espeak_ipa_lines", lambda *a, **k: (_ for _ in ()).throw(AssertionError("eSpeak must not be used for Japanese")))
    parsed = parse_text("こんにちは、せかい！", get_dialect("ja"))
    assert [s.kind for s in parsed.sentences] == ["exclamation"]
    words = [t for t in parsed.sentences[0].tokens if isinstance(t, Word)]
    flattened = [v for word in words for cluster in word.clusters for v in cluster.vowels]
    assert flattened == ["o", "i", "i", "a", "e", "a", "i"]


def test_japanese_kanji_uses_kakasi_reading_not_generic_espeak(monkeypatch, tmp_path):
    # Known equivalent reading of 鐘の音が聞こえましたか.
    known_reading = "かねのおとがきこえましたか"
    expected = [
        vowel
        for cluster in g2p.kana_vowel_clusters(known_reading)
        for vowel in cluster
    ]
    assert expected == list("aeoooaioeaiaa")

    fake_kakasi = tmp_path / "kakasi"
    fake_kakasi.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if line == '鐘の音が聞こえましたか':\n"
        "        print('kane no oto ga kiko emashitaka')\n"
        "    elif line:\n"
        "        print('kane')\n"
        "    else:\n"
        "        print('')\n",
        encoding="utf-8",
    )
    fake_kakasi.chmod(0o755)
    monkeypatch.setenv("VOWEL_CRYPT_KAKASI", str(fake_kakasi))
    monkeypatch.setattr(
        text_module,
        "espeak_ipa_lines",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("Japanese Kanji must not use generic eSpeak output")
        ),
    )

    parsed = parse_text("鐘の音が聞こえましたか？", get_dialect("ja"))
    assert [s.kind for s in parsed.sentences] == ["question"]
    words = [t for t in parsed.sentences[0].tokens if isinstance(t, Word)]
    flattened = [v for word in words for cluster in word.clusters for v in cluster.vowels]
    assert flattened == expected
    assert "chinese" not in " ".join(flattened)


def test_japanese_kanji_without_kakasi_gives_install_hint(monkeypatch):
    monkeypatch.delenv("VOWEL_CRYPT_KAKASI", raising=False)
    monkeypatch.setattr(g2p.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        text_module,
        "espeak_ipa_lines",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("must not silently fall back to eSpeak for Kanji")
        ),
    )
    with pytest.raises(TextError) as excinfo:
        parse_text("鐘の音が聞こえましたか？", get_dialect("ja"))
    message = str(excinfo.value).lower()
    assert "kakasi" in message
    assert "pipx install pykakasi" in message or "pykakasi" in message
    assert "not found" in message
    assert "kana" in message or "romaji" in message


def test_kakasi_batch_is_stdin_only_bounded_and_shell_free(monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        lines = kwargs["input"].splitlines()
        return SimpleNamespace(
            returncode=0,
            stdout="\n".join(["kane no oto"] * len(lines)) + "\n",
            stderr="",
        )

    monkeypatch.setattr(g2p.shutil, "which", lambda name: "/fake/bin/kakasi" if name == "kakasi" else None)
    monkeypatch.setattr(g2p.subprocess, "run", fake_run)
    lines = g2p.kakasi_romaji_lines(["鐘の音", "音"])
    assert lines == ["kane no oto", "kane no oto"]
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ["/fake/bin/kakasi", "-Ja", "-Ha", "-Ka", "-s"]
    assert kwargs["input"].splitlines() == ["鐘の音", "音"]
    assert kwargs["timeout"] == g2p.KAKASI_TIMEOUT_SECONDS
    assert kwargs["timeout"] > 0
    assert kwargs.get("shell", False) is False


def test_kakasi_timeout_and_missing_errors(monkeypatch):
    monkeypatch.delenv("VOWEL_CRYPT_KAKASI", raising=False)
    monkeypatch.setattr(g2p.shutil, "which", lambda name: None)
    with pytest.raises(TextError) as excinfo:
        g2p.kakasi_romaji_lines(["鐘"])
    assert "pipx install pykakasi" in str(excinfo.value).lower()
    monkeypatch.setattr(g2p.shutil, "which", lambda name: "/fake/kakasi")

    def timeout_run(args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args, timeout=kwargs["timeout"])

    monkeypatch.setattr(g2p.subprocess, "run", timeout_run)
    with pytest.raises(TextError) as excinfo:
        g2p.kakasi_romaji_lines(["鐘"])
    assert "timed out" in str(excinfo.value).lower()


@pytest.mark.skipif(shutil.which("kakasi") is None, reason="optional real kakasi CLI not on PATH")
def test_real_kakasi_cli_kanji_phrase_regression():
    parsed = parse_text("鐘の音が聞こえましたか？", get_dialect("ja"))
    words = [t for t in parsed.sentences[0].tokens if isinstance(t, Word)]
    flattened = [v for word in words for cluster in word.clusters for v in cluster.vowels]
    assert flattened == list("aeoooaioeaiaa")
