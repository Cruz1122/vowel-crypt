"""Text parsing, punctuation, and dialect phonetic rule tests."""

from __future__ import annotations

import pytest

from vowel_crypt.dialects import DIALECTS, get_dialect
from vowel_crypt.errors import TextError
from vowel_crypt.text import Cluster, Pause, Sentence, Word, parse_text, word_clusters


def clusters(word: str, code: str):
    dialect = get_dialect(code)
    return tuple(tuple(c.vowels) for c in word_clusters(word, dialect))


def test_vowels_split_into_consecutive_letter_clusters():
    assert clusters("casa", "es-419") == (("a",), ("a",))
    assert clusters("aire", "es-419") == (("a", "i"), ("e",))
    assert clusters("oía", "es-419") == (("o", "i", "a"),)
    assert clusters("hola", "en") == (("o",), ("a",))


def test_accents_and_uppercase_normalize_to_base_vowels():
    assert clusters("CANCIÓN", "es-ES") == (("a",), ("i", "o"))
    assert clusters("Árbol", "es-CO") == (("a",), ("o",))
    assert clusters("pingüino", "es-419") == (("i",), ("u", "i"), ("o",))


def test_english_phonetic_rules():
    # Silent final -e is dropped when the word has another vowel.
    assert clusters("make", "en") == (("a",),)
    # ...but not when e is the only vowel or in an -ee ending.
    assert clusters("the", "en") == (("e",),)
    assert clusters("see", "en") == (("e", "e"),)
    # y acts as a vowel unless word-initial or right after a vowel letter.
    assert clusters("my", "en") == (("i",),)
    assert clusters("yes", "en") == (("e",),)
    assert clusters("day", "en") == (("a",),)
    assert clusters("rhythm", "en") == (("i",),)


def test_spanish_phonetic_rules():
    # No silent final e in Spanish.
    assert clusters("make", "es-419") == (("a",), ("e",))
    # Word-final y is a vowel /i/ in Spanish.
    assert clusters("hoy", "es-CO") == (("o", "i"),)
    assert clusters("y", "es-ES") == (("i",),)
    assert clusters("rey", "es-419") == (("e", "i"),)
    # y between vowels/consonants is a consonant.
    assert clusters("ayer", "es-419") == (("a",), ("e",))
    # Silent u in que/qui/gue/gui, but pronounced in güe/güi.
    assert clusters("que", "es-ES") == (("e",),)
    assert clusters("queso", "es-CO") == (("e",), ("o",))
    assert clusters("guitarra", "es-419") == (("i",), ("a",), ("a",))
    assert clusters("guerra", "es-ES") == (("e",), ("a",))
    assert clusters("pingüino", "es-ES") == (("i",), ("u", "i"), ("o",))


def test_parse_text_sentence_types_and_words():
    parsed = parse_text("Hola mundo. ¿Qué tal? ¡Increíble!", get_dialect("es-419"))
    assert [s.kind for s in parsed.sentences] == ["neutral", "question", "exclamation"]
    first = parsed.sentences[0]
    assert all(isinstance(t, Word) for t in first.tokens)
    assert [t.text for t in first.tokens] == ["Hola", "mundo"]
    assert [tuple(c.vowels) for c in first.tokens[0].clusters] == [("o",), ("a",)]


def test_parse_text_question_and_exclamation_terminators():
    parsed = parse_text("¿Qué?", get_dialect("es-CO"))
    assert len(parsed.sentences) == 1
    assert parsed.sentences[0].kind == "question"

    parsed = parse_text("¡Oye!", get_dialect("es-CO"))
    assert parsed.sentences[0].kind == "exclamation"

    parsed = parse_text("Hola", get_dialect("en"))
    assert parsed.sentences[0].kind == "neutral"

    # The last terminating mark decides mixed runs.
    parsed = parse_text("¿Qué?!", get_dialect("es-419"))
    assert parsed.sentences[0].kind == "exclamation"
    parsed = parse_text("¡Oye!?", get_dialect("es-419"))
    assert parsed.sentences[0].kind == "question"


def test_parse_text_commas_and_pauses():
    parsed = parse_text("Hola, mundo; otra vez: sí.", get_dialect("es-CO"))
    kinds = [type(t).__name__ for t in parsed.sentences[0].tokens]
    assert kinds == [
        "Word",
        "Pause",
        "Word",
        "Pause",
        "Word",
        "Word",
        "Pause",
        "Word",
    ]
    pauses = [t for t in parsed.sentences[0].tokens if isinstance(t, Pause)]
    assert all(p.kind == "comma" for p in pauses)


def test_parse_text_ellipsis_and_newlines_split_sentences():
    parsed = parse_text("Hola... adiós.\n\nOtra línea", get_dialect("es-ES"))
    kinds = [s.kind for s in parsed.sentences]
    assert kinds == ["neutral", "neutral", "neutral"]
    assert len(parsed.sentences) == 3


def test_parse_text_ignores_leading_and_trailing_pauses():
    parsed = parse_text("...hola, ...", get_dialect("en"))
    # Leading ellipsis creates no empty sentence; trailing comma is removed.
    assert len(parsed.sentences) == 1
    assert parsed.sentences[0].tokens[-1].text == "hola"


def test_parse_text_without_vowels_raises_helpful_error():
    with pytest.raises(TextError) as excinfo:
        parse_text("psst 123 !?", get_dialect("en"))
    assert "vowel" in str(excinfo.value).lower()


def test_parse_text_empty_raises():
    with pytest.raises(TextError):
        parse_text("   \n\t", get_dialect("en"))


def test_dialect_codes_and_disclaimer():
    assert set(DIALECTS) == {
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
    for code, dialect in DIALECTS.items():
        assert dialect.code == code
        assert dialect.description
        assert "accent" in dialect.note.lower() or "stylized" in dialect.note.lower()
    assert get_dialect("fr").code == "fr"
    assert get_dialect("pt-BR").code == "pt"
    with pytest.raises((KeyError, ValueError)):
        get_dialect("xx")
