"""Optional local eSpeak NG grapheme-to-IPA support for native-script input.

eSpeak NG is used only as a text-to-IPA converter (never for waveform
synthesis). Native-script words are submitted as newline-separated text over
stdin in a single bounded subprocess call per render, then the returned IPA is
projected onto the shared a/e/i/o/u vowel classes.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import unicodedata
from typing import Sequence

from .errors import TextError

ESPEAK_EXECUTABLE = "espeak-ng"
ESPEAK_ENV_VAR = "VOWEL_CRYPT_ESPEAK_NG"
ESPEAK_TIMEOUT_SECONDS = 5.0
MAX_ESPEAK_BATCH_LINES = 4096
MAX_ESPEAK_BATCH_CHARS = 100_000

KAKASI_EXECUTABLE = "kakasi"
KAKASI_ENV_VAR = "VOWEL_CRYPT_KAKASI"
KAKASI_TIMEOUT_SECONDS = 3.0
KAKASI_ARGS: tuple[str, ...] = ("-Ja", "-Ha", "-Ka", "-s")
MAX_KAKASI_BATCH_LINES = 4096
MAX_KAKASI_BATCH_CHARS = 100_000
_KAKASI_INSTALL_HINT = (
    "install the optional separate kakasi CLI with 'pipx install pykakasi' "
    "(PyKakasi is GPL-3.0-or-later and is not bundled with vowel-crypt)"
)

# Projection of IPA vowel symbols (after NFD decomposition) onto the five bank
# classes. Consonants and pulmonic diacritics are deliberately absent.
IPA_VOWEL_CLASSES: dict[str, str] = {
    # a
    "a": "a",
    "ɑ": "a",
    "ɒ": "a",
    "ʌ": "a",
    "æ": "a",
    "ɐ": "a",
    "ɶ": "a",
    # e
    "e": "e",
    "ɛ": "e",
    "ə": "e",
    "ɜ": "e",
    "ɚ": "e",
    "ɝ": "e",
    "ɘ": "e",
    "ɩ": "e",
    # i
    "i": "i",
    "ɪ": "i",
    "ɨ": "i",
    "ʏ": "i",
    "y": "i",
    "ᵻ": "i",
    # o
    "o": "o",
    "ɔ": "o",
    "ɵ": "o",
    "ø": "o",
    "œ": "o",
    "ɤ": "o",
    "ɞ": "o",
    # u
    "u": "u",
    "ʊ": "u",
    "ʉ": "u",
    "ɯ": "u",
}

# eSpeak emits markers such as "(‍e‍n)" when switching voices internally.
_LANGUAGE_MARKER = re.compile(r"\([\u200c\u200dA-Za-z0-9_-]+\)")


def _resolve_executable() -> str:
    override = os.environ.get(ESPEAK_ENV_VAR, "").strip()
    if override:
        found = shutil.which(override)
        if found is None and os.path.isfile(override) and os.access(override, os.X_OK):
            found = override
        if found is None:
            raise TextError(
                f"configured eSpeak NG executable {override!r} (from {ESPEAK_ENV_VAR}) "
                "was not found or is not executable; install eSpeak NG, fix the path, "
                "or pass romanized/Latin text"
            )
        return found
    found = shutil.which(ESPEAK_EXECUTABLE)
    if found is None:
        raise TextError(
            f"native-script input requires eSpeak NG ({ESPEAK_EXECUTABLE}) for "
            "grapheme-to-IPA conversion, but it was not found on PATH; install "
            "eSpeak NG or pass romanized/Latin text"
        )
    return found


def espeak_ipa_lines(words: Sequence[str], voice: str, dialect_code: str) -> list[str]:
    """Convert native-script words to one eSpeak NG IPA line per word.

    The words are sent over stdin, never as argv tokens, so leading dashes or
    other text cannot alter the command invocation. One bounded subprocess is
    used for the whole batch.
    """
    batch = [word for word in words if word]
    if not batch:
        return []
    if len(batch) > MAX_ESPEAK_BATCH_LINES:
        raise TextError(
            f"too many native-script words ({len(batch)}) for dialect {dialect_code!r}; "
            f"the eSpeak NG batch limit is {MAX_ESPEAK_BATCH_LINES} unique words"
        )
    if any("\n" in word or "\r" in word for word in batch):
        raise TextError("internal error: native-script word contains a line break")
    payload = "\n".join(batch) + "\n"
    if len(payload) > MAX_ESPEAK_BATCH_CHARS:
        raise TextError(
            f"native-script input for dialect {dialect_code!r} is too large "
            f"(limit {MAX_ESPEAK_BATCH_CHARS} characters for one eSpeak NG batch)"
        )

    executable = _resolve_executable()
    try:
        proc = subprocess.run(
            [executable, "-q", "--ipa=3", "-v", voice],
            input=payload,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=ESPEAK_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TextError(
            f"eSpeak NG grapheme-to-IPA timed out after {ESPEAK_TIMEOUT_SECONDS:g}s "
            f"for dialect {dialect_code!r} (voice {voice!r}); try shorter text or "
            "romanized/Latin input"
        ) from exc
    except OSError as exc:
        raise TextError(
            f"could not run eSpeak NG ({executable}) for dialect {dialect_code!r}: {exc}; "
            "install eSpeak NG or pass romanized/Latin text"
        ) from exc

    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().replace("\n", " ")[:240]
        suffix = f": {detail}" if detail else ""
        raise TextError(
            f"eSpeak NG grapheme-to-IPA failed with exit code {proc.returncode} "
            f"for dialect {dialect_code!r} (voice {voice!r}){suffix}"
        )

    lines = proc.stdout.splitlines()
    if len(lines) != len(batch):
        raise TextError(
            f"eSpeak NG returned {len(lines)} IPA line(s) for {len(batch)} input "
            f"word(s) in dialect {dialect_code!r}; refusing to misalign or drop text"
        )
    return lines


def _resolve_kakasi_executable() -> str:
    override = os.environ.get(KAKASI_ENV_VAR, "").strip()
    if override:
        found = shutil.which(override)
        if found is None and os.path.isfile(override) and os.access(override, os.X_OK):
            found = override
        if found is None:
            raise TextError(
                f"configured kakasi executable {override!r} (from {KAKASI_ENV_VAR}) "
                f"was not found or is not executable; {_KAKASI_INSTALL_HINT} or use "
                "kana/romaji text"
            )
        return found
    found = shutil.which(KAKASI_EXECUTABLE)
    if found is None:
        raise TextError(
            "Japanese Kanji input requires the optional kakasi executable for local "
            f"kana/romaji normalization, but {KAKASI_EXECUTABLE!r} was not found on PATH; "
            f"{_KAKASI_INSTALL_HINT}, or use kana/romaji text"
        )
    return found


def kakasi_romaji_lines(words: Sequence[str]) -> list[str]:
    """Normalize Japanese words containing Kanji to Hepburn via optional kakasi CLI.

    Input is sent over stdin in one bounded, shell-free subprocess call; the
    executable is an optional external GPL tool installed separately from the
    MIT-licensed vowel-crypt package.
    """
    batch = [word for word in words if word]
    if not batch:
        return []
    if len(batch) > MAX_KAKASI_BATCH_LINES:
        raise TextError(
            f"too many Japanese Kanji words ({len(batch)}) for one kakasi batch; "
            f"the limit is {MAX_KAKASI_BATCH_LINES} unique words"
        )
    if any("\n" in word or "\r" in word for word in batch):
        raise TextError("internal error: Japanese word contains a line break")
    payload = "\n".join(batch) + "\n"
    if len(payload) > MAX_KAKASI_BATCH_CHARS:
        raise TextError(
            "Japanese Kanji input is too large for one kakasi batch "
            f"(limit {MAX_KAKASI_BATCH_CHARS} characters)"
        )

    executable = _resolve_kakasi_executable()
    try:
        proc = subprocess.run(
            [executable, *KAKASI_ARGS],
            input=payload,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=KAKASI_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TextError(
            f"kakasi normalization timed out after {KAKASI_TIMEOUT_SECONDS:g}s; "
            "try shorter Japanese text or kana/romaji input"
        ) from exc
    except OSError as exc:
        raise TextError(
            f"could not run kakasi ({executable}): {exc}; {_KAKASI_INSTALL_HINT} "
            "or use kana/romaji text"
        ) from exc

    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().replace("\n", " ")[:240]
        suffix = f": {detail}" if detail else ""
        raise TextError(
            f"kakasi normalization failed with exit code {proc.returncode}{suffix}"
        )

    lines = proc.stdout.splitlines()
    if len(lines) != len(batch):
        raise TextError(
            f"kakasi returned {len(lines)} reading line(s) for {len(batch)} input "
            "word(s); refusing to misalign or drop Japanese text"
        )
    return lines


_FIVE_VOWELS = "aiueo"
_KANA_TABLE: dict[str, tuple[bool, str | None]] = {}
for _chars, _consonant in (
    ("かきくけこ", "k"),
    ("がぎぐげご", "g"),
    ("さしすせそ", "s"),
    ("ざじずぜぞ", "z"),
    ("たちつてと", "t"),
    ("だぢづでど", "d"),
    ("なにぬねの", "n"),
    ("はひふへほ", "h"),
    ("ばびぶべぼ", "b"),
    ("ぱぴぷぺぽ", "p"),
    ("まみむめも", "m"),
    ("らりるれろ", "r"),
):
    for _ch, _vowel in zip(_chars, _FIVE_VOWELS):
        _KANA_TABLE[_ch] = (True, _vowel)
for _ch, _vowel in zip("あいうえお", _FIVE_VOWELS):
    _KANA_TABLE[_ch] = (False, _vowel)
for _ch, _vowel in zip("やゆよ", "auo"):
    _KANA_TABLE[_ch] = (True, _vowel)
for _ch, _vowel in zip("わを", "ao"):
    _KANA_TABLE[_ch] = (True, _vowel)
_KANA_TABLE.update(
    {
        "ゐ": (True, "i"),
        "ゑ": (True, "e"),
        "ゔ": (True, "u"),
        "ん": (True, None),
        "っ": (True, None),
    }
)
_SMALL_Y = {"ゃ": "a", "ゅ": "u", "ょ": "o"}
_SMALL_VOWEL = {"ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o", "ゎ": "a"}


def _katakana_to_hiragana(text: str) -> str:
    chars = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            chars.append(chr(code - 0x60))
        else:
            chars.append(ch)
    return "".join(chars)


def kana_vowel_clusters(text: str) -> tuple[tuple[str, ...], ...]:
    """Parse Hiragana/Katakana (and ー) locally into vowel-class clusters."""
    normalized = unicodedata.normalize("NFKC", text)
    hiragana = _katakana_to_hiragana(normalized)
    clusters: list[tuple[str, ...]] = []
    current: list[str] = []
    last_vowel: str | None = None

    def flush() -> None:
        if current:
            clusters.append(tuple(current))
            current.clear()

    def emit(has_consonant: bool, vowel: str | None) -> None:
        nonlocal last_vowel
        if has_consonant:
            flush()
        if vowel is None:
            flush()
            last_vowel = None
            return
        current.append(vowel)
        last_vowel = vowel

    i = 0
    length = len(hiragana)
    while i < length:
        ch = hiragana[i]
        if ch == "ー":
            if last_vowel is not None:
                current.append(last_vowel)
            else:
                flush()
            i += 1
            continue
        if ch in _SMALL_Y or ch in _SMALL_VOWEL:
            emit(False, _SMALL_Y.get(ch) or _SMALL_VOWEL.get(ch))
            i += 1
            continue
        info = _KANA_TABLE.get(ch)
        if info is None:
            flush()
            last_vowel = None
            i += 1
            continue
        has_consonant, vowel = info
        if i + 1 < length and vowel is not None:
            nxt = hiragana[i + 1]
            if nxt in _SMALL_Y and has_consonant and vowel == "i":
                emit(True, _SMALL_Y[nxt])
                i += 2
                continue
            if nxt in _SMALL_VOWEL and (has_consonant or ch in ("う", "ゔ")):
                emit(True, _SMALL_VOWEL[nxt])
                i += 2
                continue
        emit(has_consonant, vowel)
        i += 1
    flush()
    return tuple(clusters)


def project_ipa_vowel_clusters(ipa: str) -> tuple[tuple[str, ...], ...]:
    """Project an IPA phoneme string into maximal vowel-class clusters."""
    if not isinstance(ipa, str) or not ipa:
        return ()
    cleaned = _LANGUAGE_MARKER.sub("", ipa)
    decomposed = unicodedata.normalize("NFD", cleaned)
    clusters: list[tuple[str, ...]] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            clusters.append(tuple(current))
            current.clear()

    for ch in decomposed:
        category = unicodedata.category(ch)
        # Combining diacritics, stress/length/modifier letters, and format
        # controls do not change a vowel's bank class or break a cluster.
        if category.startswith("M") or category in ("Cf", "Sk", "Lm"):
            continue
        vowel = IPA_VOWEL_CLASSES.get(ch)
        if vowel is not None:
            current.append(vowel)
        else:
            flush()
    flush()
    return tuple(clusters)
