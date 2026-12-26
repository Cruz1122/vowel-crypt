"""Language/dialect rules for Vowel Crypt.

Each dialect is a documented, first-class set of phonetic and prosodic rules.
They are stylized presets: they shape vowel selection, timing, overlap, gains,
and cadence, but they do not claim to reproduce an exact native accent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

NOTE = (
    "Stylized dialect preset: shapes vowel timing and cadence for fictional "
    "dialogue; it does not reproduce or claim an exact native accent."
)


@dataclass(frozen=True)
class Dialect:
    """Phonetic and prosodic rule set for one dialect preset."""

    code: str
    label: str
    description: str
    note: str
    phonetic_rules: tuple[str, ...]
    prosodic_rules: tuple[str, ...]
    # Orthography / phonetics
    y_rule: str  # "en" (vowel unless word-initial or after vowel) or "final" (word-final y = i)
    silent_final_e: bool
    silent_spanish_u: bool
    unstressed_reduction: float
    stress_boost: float
    # Timing
    duration_scale: float
    final_neutral: float
    final_question: float
    final_exclamation: float
    word_gap_ms: float
    cluster_gap_ms: float
    comma_pause_ms: float
    sentence_pause_ms: float
    tail_ms: float
    overlap_ms: float
    # Pitch contour (fractions of playback rate)
    pitch_decline: float
    neutral_fall: float
    question_rise: float
    question_rise_start: float
    exclamation_onset: float
    exclamation_fall: float
    # Level (dB)
    gain_db_neutral: float
    gain_db_question: float
    gain_db_exclamation: float
    # Subtle seeded variation
    jitter_duration: float
    jitter_gain_db: float
    jitter_pitch: float
    # Additive language metadata (defaults preserve the original four presets)
    orthography: str = "default"
    native_scripts: tuple[str, ...] = ()
    espeak_voice: str = ""
    g2p_backend: str = ""
    optional: bool = False
    aliases: tuple[str, ...] = ()

    def final_lengthening(self, sentence_type: str) -> float:
        if sentence_type == "question":
            return self.final_question
        if sentence_type == "exclamation":
            return self.final_exclamation
        return self.final_neutral

    def base_gain_db(self, sentence_type: str) -> float:
        if sentence_type == "question":
            return self.gain_db_question
        if sentence_type == "exclamation":
            return self.gain_db_exclamation
        return self.gain_db_neutral

    def to_dict(self) -> dict:
        data = asdict(self)
        data["phonetic_rules"] = list(self.phonetic_rules)
        data["prosodic_rules"] = list(self.prosodic_rules)
        # Keep the original four presets' serialized shape unchanged.
        additive_defaults = {
            "orthography": "default",
            "native_scripts": (),
            "espeak_voice": "",
            "g2p_backend": "",
            "optional": False,
            "aliases": (),
        }
        for key, default in additive_defaults.items():
            if data.get(key) == default:
                data.pop(key, None)
            elif isinstance(data.get(key), tuple):
                data[key] = list(data[key])
        return data


DIALECTS: dict[str, Dialect] = {
    "en": Dialect(
        code="en",
        label="English (stylized)",
        description=(
            "English-leaning rule set: y acts as a vowel, silent final -e is "
            "dropped, and unstressed vowels shorten noticeably."
        ),
        note=NOTE,
        phonetic_rules=(
            "y maps to vowel i unless it starts a word or follows a vowel letter",
            "silent final -e is dropped when another vowel precedes it, except in -ee/-ie/-oe/-ue/-ye endings",
            "non-initial vowel events are reduced in duration and the first vowel is stressed",
        ),
        prosodic_rules=(
            "stress-timed feel with shorter vowels and wider word gaps",
            "gentle final fall for neutral lines and a broad terminal rise for questions",
            "exclamations start higher and louder with slightly shortened final vowels",
        ),
        y_rule="en",
        silent_final_e=True,
        silent_spanish_u=False,
        unstressed_reduction=0.80,
        stress_boost=1.14,
        duration_scale=0.92,
        final_neutral=1.06,
        final_question=1.16,
        final_exclamation=0.94,
        word_gap_ms=42.0,
        cluster_gap_ms=18.0,
        comma_pause_ms=190.0,
        sentence_pause_ms=320.0,
        tail_ms=70.0,
        overlap_ms=22.0,
        pitch_decline=0.070,
        neutral_fall=0.100,
        question_rise=0.260,
        question_rise_start=0.35,
        exclamation_onset=0.120,
        exclamation_fall=0.080,
        gain_db_neutral=0.0,
        gain_db_question=0.30,
        gain_db_exclamation=2.5,
        jitter_duration=0.035,
        jitter_gain_db=0.70,
        jitter_pitch=0.018,
    ),
    "es-CO": Dialect(
        code="es-CO",
        label="Colombian Spanish (stylized)",
        description=(
            "Colombian-Spanish-leaning rule set: pure five-vowel mapping, "
            "even syllable timing, relatively flat declination, and a late question rise."
        ),
        note=NOTE,
        phonetic_rules=(
            "accented vowels merge into the shared a/e/i/o/u classes",
            "word-final y is pronounced as vowel i",
            "u is silent in que/qui/gue/gui (but pronounced in güe/güi)",
        ),
        prosodic_rules=(
            "syllable-timed vowels with uniform stress and medium word gaps",
            "flatter pitch declination than the other presets",
            "questions rise late in the final vowel; exclamations are moderately louder",
        ),
        y_rule="final",
        silent_final_e=False,
        silent_spanish_u=True,
        unstressed_reduction=0.95,
        stress_boost=1.07,
        duration_scale=0.98,
        final_neutral=1.08,
        final_question=1.14,
        final_exclamation=0.98,
        word_gap_ms=35.0,
        cluster_gap_ms=14.0,
        comma_pause_ms=210.0,
        sentence_pause_ms=340.0,
        tail_ms=80.0,
        overlap_ms=26.0,
        pitch_decline=0.035,
        neutral_fall=0.065,
        question_rise=0.200,
        question_rise_start=0.55,
        exclamation_onset=0.090,
        exclamation_fall=0.050,
        gain_db_neutral=0.0,
        gain_db_question=0.20,
        gain_db_exclamation=2.0,
        jitter_duration=0.030,
        jitter_gain_db=0.60,
        jitter_pitch=0.015,
    ),
    "es-419": Dialect(
        code="es-419",
        label="Latin American Spanish (stylized)",
        description=(
            "Latin-American-Spanish-leaning rule set: fuller vowels, gradual "
            "rising question contour, and balanced phrasal pauses."
        ),
        note=NOTE,
        phonetic_rules=(
            "accented vowels merge into the shared a/e/i/o/u classes",
            "word-final y is pronounced as vowel i",
            "u is silent in que/qui/gue/gui (but pronounced in güe/güi)",
        ),
        prosodic_rules=(
            "fuller vowel durations with slightly longer overlaps and gaps",
            "gradual question rise spread across the final vowel",
            "clear final lengthening in neutral phrases and moderate exclamation lift",
        ),
        y_rule="final",
        silent_final_e=False,
        silent_spanish_u=True,
        unstressed_reduction=0.96,
        stress_boost=1.08,
        duration_scale=1.04,
        final_neutral=1.10,
        final_question=1.16,
        final_exclamation=0.96,
        word_gap_ms=38.0,
        cluster_gap_ms=17.0,
        comma_pause_ms=200.0,
        sentence_pause_ms=350.0,
        tail_ms=85.0,
        overlap_ms=28.0,
        pitch_decline=0.045,
        neutral_fall=0.080,
        question_rise=0.240,
        question_rise_start=0.25,
        exclamation_onset=0.070,
        exclamation_fall=0.060,
        gain_db_neutral=0.0,
        gain_db_question=0.25,
        gain_db_exclamation=2.2,
        jitter_duration=0.028,
        jitter_gain_db=0.65,
        jitter_pitch=0.016,
    ),
    "es-ES": Dialect(
        code="es-ES",
        label="Castilian Spanish (stylized)",
        description=(
            "Castilian-Spanish-leaning rule set: sharper consonants-pause rhythm, "
            "marked final lengthening, and steep late question rises."
        ),
        note=NOTE,
        phonetic_rules=(
            "accented vowels merge into the shared a/e/i/o/u classes",
            "word-final y is pronounced as vowel i",
            "u is silent in que/qui/gue/gui (but pronounced in güe/güi)",
        ),
        prosodic_rules=(
            "tighter word and cluster gaps with marked phrase-final lengthening",
            "steeper, later question rise than the Latin American presets",
            "exclamations have the highest onset accent and loudest lift",
        ),
        y_rule="final",
        silent_final_e=False,
        silent_spanish_u=True,
        unstressed_reduction=0.93,
        stress_boost=1.06,
        duration_scale=0.94,
        final_neutral=1.12,
        final_question=1.16,
        final_exclamation=0.92,
        word_gap_ms=32.0,
        cluster_gap_ms=12.0,
        comma_pause_ms=180.0,
        sentence_pause_ms=310.0,
        tail_ms=65.0,
        overlap_ms=24.0,
        pitch_decline=0.055,
        neutral_fall=0.095,
        question_rise=0.240,
        question_rise_start=0.65,
        exclamation_onset=0.140,
        exclamation_fall=0.090,
        gain_db_neutral=0.0,
        gain_db_question=0.30,
        gain_db_exclamation=2.8,
        jitter_duration=0.032,
        jitter_gain_db=0.75,
        jitter_pitch=0.020,
    ),
    "pt": Dialect(
        code="pt",
        label="Brazilian Portuguese (stylized)",
        description=(
            "Brazilian-Portuguese-leaning rule set: nasal and accented vowels "
            "merge into the five classes, final unstressed -e/-o reduce to i/u, "
            "and phrasing is syllable-timed with a clear final question rise."
        ),
        note=NOTE,
        phonetic_rules=(
            "accented and nasal vowels (ã/õ/ç etc.) project onto the shared a/e/i/o/u classes",
            "final unstressed -e maps to i and final unstressed -o maps to u",
            "u is silent in que/qui/gue/gui; word-final y maps to i",
        ),
        prosodic_rules=(
            "syllable-timed cadence with moderately full vowels and short overlaps",
            "balanced final lengthening with a mid-phrase question rise",
            "exclamations lift moderately without shortening the final vowel sharply",
        ),
        y_rule="final",
        silent_final_e=False,
        silent_spanish_u=True,
        unstressed_reduction=0.90,
        stress_boost=1.10,
        duration_scale=1.02,
        final_neutral=1.12,
        final_question=1.20,
        final_exclamation=0.95,
        word_gap_ms=36.0,
        cluster_gap_ms=15.0,
        comma_pause_ms=195.0,
        sentence_pause_ms=330.0,
        tail_ms=75.0,
        overlap_ms=30.0,
        pitch_decline=0.050,
        neutral_fall=0.085,
        question_rise=0.270,
        question_rise_start=0.45,
        exclamation_onset=0.100,
        exclamation_fall=0.070,
        gain_db_neutral=0.0,
        gain_db_question=0.35,
        gain_db_exclamation=2.3,
        jitter_duration=0.033,
        jitter_gain_db=0.70,
        jitter_pitch=0.017,
        orthography="portuguese",
        aliases=("pt-BR", "pt_BR"),
    ),
    "fr": Dialect(
        code="fr",
        label="French (stylized)",
        description=(
            "French-leaning rule set: silent final -e/-es/-ent drop out, y maps "
            "to i, que/qui keep a silent u, and phrasing has tighter word gaps "
            "with a broad, gradual question contour."
        ),
        note=NOTE,
        phonetic_rules=(
            "accented vowels merge into the shared a/e/i/o/u classes",
            "silent final -e, -es, and -ent are dropped when another vowel precedes them",
            "u is silent in que/qui/gue/gui; y maps to i in any position",
        ),
        prosodic_rules=(
            "syllable-timed phrasing with tighter word gaps and smooth overlaps",
            "strong final lengthening and a broad, gradual question rise",
            "exclamations are lifted with a modest final fall",
        ),
        y_rule="always",
        silent_final_e=False,
        silent_spanish_u=True,
        unstressed_reduction=0.88,
        stress_boost=1.12,
        duration_scale=1.00,
        final_neutral=1.14,
        final_question=1.22,
        final_exclamation=0.93,
        word_gap_ms=30.0,
        cluster_gap_ms=15.0,
        comma_pause_ms=205.0,
        sentence_pause_ms=345.0,
        tail_ms=78.0,
        overlap_ms=32.0,
        pitch_decline=0.040,
        neutral_fall=0.075,
        question_rise=0.300,
        question_rise_start=0.50,
        exclamation_onset=0.110,
        exclamation_fall=0.065,
        gain_db_neutral=0.0,
        gain_db_question=0.40,
        gain_db_exclamation=2.4,
        jitter_duration=0.031,
        jitter_gain_db=0.68,
        jitter_pitch=0.019,
        orthography="french",
        aliases=("fr-FR", "fr_FR"),
    ),
    "de": Dialect(
        code="de",
        label="German (stylized)",
        description=(
            "German-leaning rule set: umlauts map ä→e, ö→o, ü→i, ie collapses "
            "to a single i class, and stress-timed phrasing uses wide word gaps "
            "and crisp overlaps."
        ),
        note=NOTE,
        phonetic_rules=(
            "umlauts map ä→e, ö→o, ü→i; y maps to i in any position",
            "the letter sequence ie collapses to a single i class",
            "other accented vowels merge into the shared a/e/i/o/u classes",
        ),
        prosodic_rules=(
            "stress-timed feel with strong unstressed reduction and wider word gaps",
            "declination is more pronounced with a firm neutral fall",
            "questions rise later and exclamations have a sharp onset accent",
        ),
        y_rule="always",
        silent_final_e=False,
        silent_spanish_u=False,
        unstressed_reduction=0.82,
        stress_boost=1.18,
        duration_scale=0.96,
        final_neutral=1.08,
        final_question=1.17,
        final_exclamation=0.90,
        word_gap_ms=46.0,
        cluster_gap_ms=13.0,
        comma_pause_ms=185.0,
        sentence_pause_ms=315.0,
        tail_ms=60.0,
        overlap_ms=18.0,
        pitch_decline=0.075,
        neutral_fall=0.110,
        question_rise=0.210,
        question_rise_start=0.60,
        exclamation_onset=0.150,
        exclamation_fall=0.095,
        gain_db_neutral=0.0,
        gain_db_question=0.25,
        gain_db_exclamation=2.7,
        jitter_duration=0.036,
        jitter_gain_db=0.80,
        jitter_pitch=0.021,
        orthography="german",
        aliases=("de-DE", "de_DE"),
    ),
    "ru": Dialect(
        code="ru",
        label="Russian (stylized)",
        description=(
            "Russian-leaning rule set: Cyrillic input is converted to IPA by "
            "local eSpeak NG (grapheme-to-IPA only) and projected onto a/e/i/o/u; "
            "stress-timed phrasing uses strong vowel reduction. Latin input uses "
            "a romanized fallback."
        ),
        note=(
            NOTE
            + " Native-script input uses optional local eSpeak NG for "
            "grapheme-to-IPA only; no eSpeak audio is rendered."
        ),
        phonetic_rules=(
            "Cyrillic text is converted to IPA with local eSpeak NG voice 'ru' and vowels map to a/e/i/o/u",
            "consonant-only clitics contribute zero vowel events; the full utterance must still produce vowels",
            "Latin/romanized text falls back to Latin vowels, with word-final y mapping to i",
            "all IPA vowel symbols project onto the shared five classes",
        ),
        prosodic_rules=(
            "stress-timed phrasing with strong unstressed reduction and compact clusters",
            "firm neutral declination and a late, moderate question rise",
            "exclamations have a strong onset accent with a brisk final fall",
        ),
        y_rule="final",
        silent_final_e=False,
        silent_spanish_u=False,
        unstressed_reduction=0.78,
        stress_boost=1.20,
        duration_scale=0.90,
        final_neutral=1.05,
        final_question=1.15,
        final_exclamation=0.90,
        word_gap_ms=44.0,
        cluster_gap_ms=12.0,
        comma_pause_ms=195.0,
        sentence_pause_ms=330.0,
        tail_ms=68.0,
        overlap_ms=16.0,
        pitch_decline=0.065,
        neutral_fall=0.115,
        question_rise=0.230,
        question_rise_start=0.50,
        exclamation_onset=0.130,
        exclamation_fall=0.085,
        gain_db_neutral=0.0,
        gain_db_question=0.30,
        gain_db_exclamation=2.6,
        jitter_duration=0.038,
        jitter_gain_db=0.75,
        jitter_pitch=0.020,
        orthography="romanized",
        native_scripts=("Cyrillic",),
        espeak_voice="ru",
        g2p_backend="espeak",
        aliases=("ru-RU", "ru_RU"),
    ),
    "ja": Dialect(
        code="ja",
        label="Japanese (stylized)",
        description=(
            "Japanese-leaning rule set: kana is parsed locally; Japanese text "
            "containing Kanji is normalized to Hepburn reading through the "
            "optional separate kakasi CLI from PyKakasi (GPL-3.0-or-later), "
            "then vowels project onto a/e/i/o/u. Mora-timed phrasing keeps "
            "vowels even; romaji input works as a fallback."
        ),
        note=(
            NOTE
            + " Kana is parsed locally; Kanji normalization uses the optional "
            "separate kakasi CLI from PyKakasi (GPL-3.0-or-later, install with "
            "'pipx install pykakasi'); no waveform is generated by external tools."
        ),
        phonetic_rules=(
            "Hiragana and Katakana are parsed locally into mora vowels and projected onto a/e/i/o/u (ん and っ add no vowel; ー lengthens)",
            "Japanese text containing Kanji is normalized with the optional separate kakasi CLI from PyKakasi ('pipx install pykakasi') into Hepburn reading before vowel extraction",
            "romaji/Latin fallback uses Latin vowels, with word-final y mapping to i",
        ),
        prosodic_rules=(
            "mora-timed phrasing with even vowels, small stress boosts, and tight gaps",
            "gentle pitch declination with a late question rise and strong final lengthening",
            "exclamations lift gently with a short onset accent",
        ),
        y_rule="final",
        silent_final_e=False,
        silent_spanish_u=False,
        unstressed_reduction=0.98,
        stress_boost=1.03,
        duration_scale=0.95,
        final_neutral=1.15,
        final_question=1.20,
        final_exclamation=0.96,
        word_gap_ms=26.0,
        cluster_gap_ms=10.0,
        comma_pause_ms=170.0,
        sentence_pause_ms=300.0,
        tail_ms=55.0,
        overlap_ms=14.0,
        pitch_decline=0.030,
        neutral_fall=0.070,
        question_rise=0.190,
        question_rise_start=0.70,
        exclamation_onset=0.080,
        exclamation_fall=0.045,
        gain_db_neutral=0.0,
        gain_db_question=0.22,
        gain_db_exclamation=1.9,
        jitter_duration=0.022,
        jitter_gain_db=0.55,
        jitter_pitch=0.014,
        orthography="romanized",
        native_scripts=("Hiragana", "Katakana", "Han"),
        g2p_backend="japanese",
        aliases=("ja-JP", "ja_JP"),
    ),
    "zh": Dialect(
        code="zh",
        label="Mandarin Chinese (stylized)",
        description=(
            "Mandarin-leaning rule set: Han text is converted to IPA by local "
            "eSpeak NG (grapheme-to-IPA only) and projected onto a/e/i/o/u; "
            "syllable-timed phrasing is compact with gentle contours. Pinyin "
            "input works as a romanized fallback."
        ),
        note=(
            NOTE
            + " Native-script input uses optional local eSpeak NG for "
            "grapheme-to-IPA only; no eSpeak audio is rendered."
        ),
        phonetic_rules=(
            "Han text is converted to IPA with local eSpeak NG voice 'cmn' and vowels map to a/e/i/o/u",
            "pinyin/romanized fallback maps accented vowels to base letters; tone marks and numbers do not add vowels",
            "word-final y maps to i in romanized fallback",
        ),
        prosodic_rules=(
            "syllable-timed phrasing with compact gaps and even vowel durations",
            "gentle declination and a mid-to-late question rise",
            "exclamations lift lightly with compact final lengthening",
        ),
        y_rule="final",
        silent_final_e=False,
        silent_spanish_u=False,
        unstressed_reduction=0.94,
        stress_boost=1.06,
        duration_scale=0.98,
        final_neutral=1.10,
        final_question=1.16,
        final_exclamation=0.95,
        word_gap_ms=28.0,
        cluster_gap_ms=11.0,
        comma_pause_ms=160.0,
        sentence_pause_ms=290.0,
        tail_ms=58.0,
        overlap_ms=15.0,
        pitch_decline=0.038,
        neutral_fall=0.078,
        question_rise=0.210,
        question_rise_start=0.60,
        exclamation_onset=0.095,
        exclamation_fall=0.055,
        gain_db_neutral=0.0,
        gain_db_question=0.28,
        gain_db_exclamation=2.1,
        jitter_duration=0.024,
        jitter_gain_db=0.60,
        jitter_pitch=0.013,
        orthography="romanized",
        native_scripts=("Han",),
        espeak_voice="cmn",
        g2p_backend="espeak",
        aliases=("zh-CN", "zh-Hans", "cmn", "zh_CN", "zh_cmn"),
    ),
    "ar": Dialect(
        code="ar",
        label="Arabic (stylized)",
        description=(
            "Arabic-leaning rule set: Arabic script is converted to IPA by local "
            "eSpeak NG (grapheme-to-IPA only) and projected onto a/e/i/o/u; "
            "unvowelled tokens that yield no eSpeak vowels are approximated with "
            "short neutral bank pulses instead of being dropped. Syllable-timed "
            "phrasing uses balanced pauses and a moderate rise; romanized input "
            "uses a vowel fallback."
        ),
        note=(
            NOTE
            + " Native-script input uses optional local eSpeak NG for "
            "grapheme-to-IPA only; no eSpeak audio is rendered."
        ),
        phonetic_rules=(
            "Arabic text is converted to IPA with local eSpeak NG voice 'ar' and vowels map to a/e/i/o/u",
            "unvocalized Arabic short vowels follow eSpeak NG output; long vowels are always projected",
            "vowelless Arabic tokens use short neutral (e-class) bank pulses as a documented approximation and are flagged as fallback events",
            "romanized fallback uses Latin vowels, with word-final y mapping to i",
        ),
        prosodic_rules=(
            "syllable-timed phrasing with balanced word gaps and medium overlaps",
            "flatter declination with a moderate, earlier question rise",
            "neutral fallback pulses are shorter and slightly quieter than normal vowels",
            "exclamations have a clear onset accent and a relaxed final fall",
        ),
        y_rule="final",
        silent_final_e=False,
        silent_spanish_u=False,
        unstressed_reduction=0.92,
        stress_boost=1.09,
        duration_scale=1.00,
        final_neutral=1.12,
        final_question=1.18,
        final_exclamation=0.94,
        word_gap_ms=34.0,
        cluster_gap_ms=16.0,
        comma_pause_ms=200.0,
        sentence_pause_ms=335.0,
        tail_ms=72.0,
        overlap_ms=20.0,
        pitch_decline=0.042,
        neutral_fall=0.085,
        question_rise=0.250,
        question_rise_start=0.40,
        exclamation_onset=0.120,
        exclamation_fall=0.070,
        gain_db_neutral=0.0,
        gain_db_question=0.32,
        gain_db_exclamation=2.35,
        jitter_duration=0.029,
        jitter_gain_db=0.66,
        jitter_pitch=0.016,
        orthography="romanized",
        native_scripts=("Arabic",),
        espeak_voice="ar",
        g2p_backend="espeak",
        aliases=("ar-SA", "ar_SA"),
    ),
    "it": Dialect(
        code="it",
        label="Italian (stylized, optional native-bank preset)",
        description=(
            "Optional Italian preset for a later native bank, not counted in the "
            "nine-language target set: simple five-vowel orthography keeps all "
            "written final vowels and uses a musical, syllable-timed cadence."
        ),
        note=(
            NOTE
            + " Optional later native-bank preset; not counted in the "
            "nine-language target set."
        ),
        phonetic_rules=(
            "accented vowels merge into the shared a/e/i/o/u classes",
            "all written vowels, including word-final vowels, are rendered",
            "y maps to i in any position; other consonants do not add vowels",
        ),
        prosodic_rules=(
            "syllable-timed phrasing with full final vowels and medium overlaps",
            "smooth declination with a clear, moderately early question rise",
            "exclamations lift with a rounded onset and steady final fall",
        ),
        y_rule="always",
        silent_final_e=False,
        silent_spanish_u=False,
        unstressed_reduction=0.94,
        stress_boost=1.11,
        duration_scale=1.03,
        final_neutral=1.13,
        final_question=1.20,
        final_exclamation=0.95,
        word_gap_ms=31.0,
        cluster_gap_ms=16.0,
        comma_pause_ms=190.0,
        sentence_pause_ms=325.0,
        tail_ms=74.0,
        overlap_ms=27.0,
        pitch_decline=0.048,
        neutral_fall=0.082,
        question_rise=0.255,
        question_rise_start=0.48,
        exclamation_onset=0.115,
        exclamation_fall=0.062,
        gain_db_neutral=0.0,
        gain_db_question=0.34,
        gain_db_exclamation=2.45,
        jitter_duration=0.030,
        jitter_gain_db=0.69,
        jitter_pitch=0.018,
        orthography="italian",
        optional=True,
        aliases=("it-IT", "it_IT"),
    ),
}

DIALECT_CODES: tuple[str, ...] = tuple(DIALECTS)
TARGET_LANGUAGE_COUNT = 9
TARGET_DIALECT_CODES: tuple[str, ...] = tuple(
    code for code in DIALECT_CODES if not DIALECTS[code].optional
)
OPTIONAL_DIALECT_CODES: tuple[str, ...] = tuple(
    code for code in DIALECT_CODES if DIALECTS[code].optional
)
DIALECT_ALIASES: dict[str, str] = {
    alias: dialect.code
    for dialect in DIALECTS.values()
    for alias in dialect.aliases
}
# Common aliases for the original presets (kept out of their serialized shape).
DIALECT_ALIASES.update(
    {
        "en-US": "en",
        "en-GB": "en",
        "es": "es-419",
        "es-LatAm": "es-419",
    }
)


def resolve_dialect_code(code: str) -> str:
    """Resolve a canonical dialect code or alias, case-insensitively."""
    if not isinstance(code, str) or not code.strip():
        choices = ", ".join(DIALECT_CODES)
        raise ValueError(f"unknown dialect {code!r}; choose one of: {choices}")
    raw = code.strip()
    if raw in DIALECTS:
        return raw
    folded = raw.casefold()
    for canonical in DIALECT_CODES:
        if canonical.casefold() == folded:
            return canonical
    for alias, canonical in DIALECT_ALIASES.items():
        if alias.casefold() == folded:
            return canonical
    choices = ", ".join(DIALECT_CODES)
    raise ValueError(f"unknown dialect {code!r}; choose one of: {choices}")


def get_dialect(code: str) -> Dialect:
    """Return the dialect rule set for a canonical code or alias."""
    canonical = resolve_dialect_code(code)
    return DIALECTS[canonical]
