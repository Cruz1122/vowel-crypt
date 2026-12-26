"""Text parsing and dialect/language-aware vowel extraction."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Union

from .dialects import Dialect
from .errors import TextError
from .g2p import (
    espeak_ipa_lines,
    kakasi_romaji_lines,
    kana_vowel_clusters,
    project_ipa_vowel_clusters,
)

_VOWEL_BASE = frozenset("aeiou")
_SENTENCE_TERMINATORS = frozenset(".!?…")
_ENGLISH_KEEP_ENDINGS = ("ee", "ie", "oe", "ue", "ye")
_NO_VOWELS_MESSAGE = (
    "text contains no vowels to render; include at least one of a, e, i, o, u "
    "(or supported native-script text for ru/ja/zh/ar)"
)

# Fullwidth and Arabic-script punctuation share the ASCII structural roles.
_PUNCT_TRANSLATION = str.maketrans(
    {
        "。": ".",
        "．": ".",
        "｡": ".",
        "！": "!",
        "？": "?",
        "，": ",",
        "、": ",",
        "､": ",",
        "；": ";",
        "：": ":",
        "،": ",",
        "؛": ";",
        "؟": "?",
        "۔": ".",
    }
)


@dataclass(frozen=True)
class Cluster:
    """A maximal run of vowel letters inside one word."""

    vowels: tuple[str, ...]
    fallback: bool = False


@dataclass(frozen=True)
class Word:
    """One parsed word carrying its vowel clusters."""

    text: str
    clusters: tuple[Cluster, ...]


@dataclass(frozen=True)
class Pause:
    """A phrase-internal pause created by punctuation."""

    kind: str = "comma"


Token = Union[Word, Pause]


@dataclass(frozen=True)
class Sentence:
    """One parsed sentence/clause with its prosodic type."""

    index: int
    kind: str  # neutral | question | exclamation
    tokens: tuple[Token, ...]
    terminator: str = ""


@dataclass(frozen=True)
class ParsedText:
    sentences: tuple[Sentence, ...]


@dataclass(frozen=True)
class _LexWord:
    text: str


@dataclass(frozen=True)
class _RawSentence:
    kind: str
    terminator: str
    tokens: tuple[Union[_LexWord, Pause], ...]


def _base_vowel(letter: str) -> str | None:
    base = unicodedata.normalize("NFD", letter)[0].lower()
    return base if base in _VOWEL_BASE else None


def _char_script(char: str) -> str | None:
    if not char.isalpha():
        return None
    name = unicodedata.name(char, "")
    if name.startswith("LATIN"):
        return "Latin"
    if name.startswith("CYRILLIC"):
        return "Cyrillic"
    if name.startswith("HIRAGANA"):
        return "Hiragana"
    if name.startswith("KATAKANA") or name.startswith("HALFWIDTH KATAKANA"):
        return "Katakana"
    if name.startswith("CJK") or name.startswith("IDEOGRAPHIC ITERATION MARK"):
        return "Han"
    if name.startswith("ARABIC"):
        return "Arabic"
    if name.startswith("HANGUL"):
        return "Hangul"
    if name.startswith("GREEK"):
        return "Greek"
    return "Other"


def _word_scripts(word: str) -> set[str]:
    scripts: set[str] = set()
    for ch in word:
        if unicodedata.category(ch).startswith("M"):
            continue
        script = _char_script(ch)
        if script is not None:
            scripts.add(script)
    return scripts


def _unsupported_script_message(dialect: Dialect, scripts: set[str], word: str) -> str:
    names = ", ".join(sorted(scripts)) or "unknown"
    native = ", ".join(dialect.native_scripts) if dialect.native_scripts else "none"
    return (
        f"word {word!r} uses unsupported script(s) [{names}] for dialect "
        f"{dialect.code!r} (supported: Latin/romanized or native {native}); "
        "romanize the text or choose a dialect that supports that script"
    )


def _letter_vowel(letters: list[str], index: int, dialect: Dialect) -> str | None:
    ch = letters[index]
    if dialect.orthography == "german":
        override = {"ä": "e", "ö": "o", "ü": "i"}.get(ch)
        if override is not None:
            return override
    vowel = _base_vowel(ch)
    if vowel is None:
        return None
    if dialect.orthography == "portuguese" and index == len(letters) - 1:
        if ch == "e":
            return "i"
        if ch == "o":
            return "u"
    return vowel


def _orthographic_word_clusters(word: str, dialect: Dialect) -> tuple[Cluster, ...]:
    normalized = unicodedata.normalize("NFC", word.lower())
    letters = [ch for ch in normalized if ch.isalpha()]
    if not letters:
        return ()

    silent: set[int] = set()
    orthography = dialect.orthography

    if dialect.silent_spanish_u:
        for i, ch in enumerate(letters):
            if (
                ch == "u"
                and i > 0
                and letters[i - 1] in ("g", "q")
                and i + 1 < len(letters)
                and _base_vowel(letters[i + 1]) in ("e", "i")
            ):
                silent.add(i)

    if dialect.silent_final_e:
        if (
            len(letters) >= 3
            and letters[-1] == "e"
            and not "".join(letters).endswith(_ENGLISH_KEEP_ENDINGS)
            and any(_base_vowel(ch) for ch in letters[:-1])
        ):
            silent.add(len(letters) - 1)

    if orthography == "french":
        candidate: int | None = None
        if len(letters) >= 2 and letters[-1] == "e":
            candidate = len(letters) - 1
        elif len(letters) >= 3 and letters[-2:] == ["e", "s"]:
            candidate = len(letters) - 2
        elif len(letters) >= 4 and letters[-3:] == ["e", "n", "t"]:
            candidate = len(letters) - 3
        if (
            candidate is not None
            and candidate > 0
            and any(_base_vowel(letters[j]) for j in range(candidate))
        ):
            silent.add(candidate)

    skip: set[int] = set()
    if orthography == "german":
        for i in range(len(letters) - 1):
            if letters[i] == "i" and letters[i + 1] == "e":
                skip.add(i + 1)

    clusters: list[Cluster] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            clusters.append(Cluster(tuple(current)))
            current.clear()

    for i, ch in enumerate(letters):
        if i in skip:
            continue
        vowel: str | None = None
        if i in silent:
            vowel = None
        else:
            vowel = _letter_vowel(letters, i, dialect)
            if vowel is None and ch == "y":
                if dialect.y_rule == "always":
                    vowel = "i"
                elif dialect.y_rule == "final":
                    if i == len(letters) - 1:
                        vowel = "i"
                elif dialect.y_rule == "en":
                    previous_is_vowel = i > 0 and _base_vowel(letters[i - 1]) is not None
                    if i > 0 and not previous_is_vowel:
                        vowel = "i"
        if vowel is not None:
            current.append(vowel)
        else:
            flush()
    flush()
    return tuple(clusters)


def _word_mode(word: str, dialect: Dialect) -> str:
    scripts = _word_scripts(word)
    if scripts <= {"Latin"}:
        return "latin"
    native_scripts = set(dialect.native_scripts)
    backend = dialect.g2p_backend
    if backend == "japanese":
        if (
            native_scripts
            and scripts & native_scripts
            and scripts <= native_scripts | {"Latin"}
        ):
            if "Han" in scripts or "Latin" in scripts:
                return "kakasi"
            return "kana"
    elif backend == "espeak":
        if native_scripts and scripts <= native_scripts and dialect.espeak_voice:
            return "espeak"
    raise TextError(_unsupported_script_message(dialect, scripts, word))


def _latin_reading_clusters(reading: str, dialect: Dialect) -> tuple[Cluster, ...]:
    clusters: list[Cluster] = []
    buffer: list[str] = []
    for ch in reading:
        if ch.isalpha():
            buffer.append(ch)
        else:
            if buffer:
                clusters.extend(_orthographic_word_clusters("".join(buffer), dialect))
                buffer.clear()
    if buffer:
        clusters.extend(_orthographic_word_clusters("".join(buffer), dialect))
    return tuple(clusters)


def _kana_clusters(word: str) -> tuple[Cluster, ...]:
    return tuple(Cluster(vowels) for vowels in kana_vowel_clusters(word))


def _kakasi_clusters(word: str, dialect: Dialect) -> tuple[Cluster, ...]:
    lines = kakasi_romaji_lines([word])
    return _latin_reading_clusters(lines[0], dialect)


def _arabic_fallback_cluster() -> Cluster:
    # Conservative approximation for unvowelled Arabic tokens whose eSpeak
    # output has no vowel symbols: one short neutral schwa-class bank pulse.
    return Cluster(("e",), fallback=True)


def _espeak_word_clusters(word: str, dialect: Dialect, ipa: str) -> tuple[Cluster, ...]:
    projected = project_ipa_vowel_clusters(ipa)
    clusters = tuple(Cluster(vowels) for vowels in projected)
    if clusters:
        return clusters
    if dialect.code == "ar":
        return (_arabic_fallback_cluster(),)
    return ()


def _espeak_clusters(word: str, dialect: Dialect) -> tuple[Cluster, ...]:
    lines = espeak_ipa_lines(
        [word], voice=dialect.espeak_voice, dialect_code=dialect.code
    )
    return _espeak_word_clusters(word, dialect, lines[0])


def word_clusters(word: str, dialect: Dialect) -> tuple[Cluster, ...]:
    """Extract vowel clusters from one word, including native-script G2P."""
    if not isinstance(word, str):
        raise TextError(f"word must be a string (got {type(word).__name__})")
    mode = _word_mode(word, dialect)
    if mode == "latin":
        return _orthographic_word_clusters(word, dialect)
    if mode == "kana":
        return _kana_clusters(word)
    if mode == "kakasi":
        return _kakasi_clusters(word, dialect)
    return _espeak_clusters(word, dialect)


def _classify_terminator(run: str) -> tuple[str, str]:
    last_mark = run[-1]
    if last_mark == "?":
        return "question", run
    if last_mark == "!":
        return "exclamation", run
    return "neutral", run


def _lex_text(text: str) -> list[_RawSentence]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").translate(_PUNCT_TRANSLATION)
    raw_sentences: list[_RawSentence] = []
    tokens: list[Union[_LexWord, Pause]] = []
    word_buffer: list[str] = []

    def flush_word() -> None:
        if not word_buffer:
            return
        raw_word = "".join(word_buffer)
        word_buffer.clear()
        word = raw_word.strip("'’")
        if not word:
            return
        tokens.append(_LexWord(text=word))

    def add_pause(kind: str = "comma") -> None:
        if tokens and not isinstance(tokens[-1], Pause):
            tokens.append(Pause(kind=kind))

    def flush_sentence(kind: str, terminator: str) -> None:
        flush_word()
        cleaned: list[Union[_LexWord, Pause]] = []
        for token in tokens:
            if isinstance(token, Pause):
                if not cleaned or isinstance(cleaned[-1], Pause):
                    continue
            cleaned.append(token)
        while cleaned and isinstance(cleaned[-1], Pause):
            cleaned.pop()
        tokens.clear()
        if any(isinstance(token, _LexWord) for token in cleaned):
            raw_sentences.append(
                _RawSentence(
                    kind=kind,
                    terminator=terminator,
                    tokens=tuple(cleaned),
                )
            )

    i = 0
    length = len(normalized)
    while i < length:
        ch = normalized[i]
        if ch.isalpha() or unicodedata.category(ch).startswith("M"):
            word_buffer.append(ch)
            i += 1
        elif unicodedata.category(ch) == "Cf":
            # Zero-width format controls do not split native-script words.
            i += 1
        elif ch in ("'", "’"):
            if word_buffer:
                word_buffer.append(ch)
            i += 1
        elif ch in (",", ";", ":", "—", "–"):
            flush_word()
            add_pause("comma")
            i += 1
        elif ch in _SENTENCE_TERMINATORS:
            flush_word()
            j = i
            while j < length and normalized[j] in _SENTENCE_TERMINATORS:
                j += 1
            run = normalized[i:j]
            kind, terminator = _classify_terminator(run)
            flush_sentence(kind, terminator)
            i = j
        elif ch == "\n":
            flush_word()
            if tokens:
                flush_sentence("neutral", "\n")
            i += 1
        elif ch.isspace():
            flush_word()
            i += 1
        elif ch.isdigit():
            flush_word()
            i += 1
        else:
            # Quotes, parentheses, opening ¿/¡, hyphens, symbols: word boundary only.
            flush_word()
            i += 1

    flush_word()
    if tokens:
        flush_sentence("neutral", "")

    return raw_sentences


def parse_text(text: str, dialect: Dialect) -> ParsedText:
    """Split text into sentences, words, vowel clusters, and internal pauses."""
    if not isinstance(text, str) or not text.strip():
        raise TextError("text must be a non-empty string containing at least one vowel")

    raw_sentences = _lex_text(text)
    all_words = [
        token.text
        for sentence in raw_sentences
        for token in sentence.tokens
        if isinstance(token, _LexWord)
    ]
    if not all_words:
        raise TextError(_NO_VOWELS_MESSAGE)

    word_modes: dict[str, str] = {}
    latin_unique: list[str] = []
    kana_unique: list[str] = []
    kakasi_unique: list[str] = []
    espeak_unique: list[str] = []
    for word in all_words:
        if word in word_modes:
            continue
        mode = _word_mode(word, dialect)
        word_modes[word] = mode
        if mode == "latin":
            latin_unique.append(word)
        elif mode == "kana":
            kana_unique.append(word)
        elif mode == "kakasi":
            kakasi_unique.append(word)
        else:
            espeak_unique.append(word)

    clusters_by_word: dict[str, tuple[Cluster, ...]] = {}
    if kana_unique:
        for word in kana_unique:
            clusters_by_word[word] = _kana_clusters(word)
    if kakasi_unique:
        reading_lines = kakasi_romaji_lines(kakasi_unique)
        if len(reading_lines) != len(kakasi_unique):  # pragma: no cover - g2p checks
            raise TextError("internal error: kakasi output line count mismatch")
        for word, reading in zip(kakasi_unique, reading_lines):
            # A consonant-only native token may legitimately contribute no
            # vowel events; the whole utterance still must produce vowels.
            clusters_by_word[word] = _latin_reading_clusters(reading, dialect)
    if espeak_unique:
        ipa_lines = espeak_ipa_lines(
            espeak_unique, voice=dialect.espeak_voice, dialect_code=dialect.code
        )
        if len(ipa_lines) != len(espeak_unique):  # pragma: no cover - g2p checks
            raise TextError("internal error: eSpeak NG output line count mismatch")
        for word, ipa in zip(espeak_unique, ipa_lines):
            clusters_by_word[word] = _espeak_word_clusters(word, dialect, ipa)
    for word in latin_unique:
        clusters_by_word[word] = _orthographic_word_clusters(word, dialect)

    sentences: list[Sentence] = []
    for raw_sentence in raw_sentences:
        built: list[Token] = []
        for token in raw_sentence.tokens:
            if isinstance(token, Pause):
                built.append(token)
            else:
                clusters = clusters_by_word.get(token.text, ())
                if clusters:
                    built.append(Word(text=token.text, clusters=clusters))
        cleaned: list[Token] = []
        for token in built:
            if isinstance(token, Pause):
                if not cleaned or isinstance(cleaned[-1], Pause):
                    continue
            cleaned.append(token)
        while cleaned and isinstance(cleaned[-1], Pause):
            cleaned.pop()
        if any(isinstance(token, Word) for token in cleaned):
            sentences.append(
                Sentence(
                    index=len(sentences),
                    kind=raw_sentence.kind,
                    tokens=tuple(cleaned),
                    terminator=raw_sentence.terminator,
                )
            )

    if not sentences:
        raise TextError(_NO_VOWELS_MESSAGE)
    return ParsedText(sentences=tuple(sentences))
