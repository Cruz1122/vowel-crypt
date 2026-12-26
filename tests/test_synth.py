"""Rendering, selection, cadence, dialect, and determinism tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vowel_crypt.bank import load_bank
from vowel_crypt.dialects import DIALECTS
from vowel_crypt.errors import RenderError
from vowel_crypt.synth import render
from conftest import dominant_frequency, make_tone, read_test_wav, rms, write_test_wav


def event_labels(metadata):
    return [(e["kind"], e["from"], e["to"]) for e in metadata["events"]]


def save_wav(path: Path, samples: np.ndarray) -> None:
    from vowel_crypt.audio import write_wav

    write_wav(path, samples)


def test_render_basic_structure(full_bank):
    bank = load_bank(full_bank)
    result = render(bank, "hola", "es-CO", seed=7)
    samples = result.samples
    meta = result.metadata
    assert samples.ndim == 1
    assert samples.size == meta["frames"]
    assert samples.size > 0
    assert np.isfinite(samples).all()
    assert meta["sample_rate"] == 44100
    assert meta["channels"] == 1
    assert meta["sample_width_bits"] == 16
    assert meta["seed"] == 7
    assert meta["dialect"] == "es-CO"
    assert meta["bank"]["name"] == "Full Tone Bank"
    assert meta["text"] == "hola"
    assert meta["duration_seconds"] == pytest.approx(meta["frames"] / 44100, abs=1e-9)
    assert meta["sentences"][0]["type"] == "neutral"
    assert len(meta["events"]) == 2
    assert [e["index"] for e in meta["events"]] == [0, 1]
    for event in meta["events"]:
        assert event["sentence"] == 0
        assert event["word"] in (0, 1)
        assert event["start"] >= 0.0
        assert event["end"] > event["start"]
        assert event["duration"] == pytest.approx(event["end"] - event["start"], abs=1e-4)
        assert event["file"].endswith(".wav")
        assert event["unit"]["file"] == event["file"]


def test_transition_units_preferred_for_adjacent_vowels(full_bank):
    bank = load_bank(full_bank)
    result = render(bank, "oía", "es-419", seed=1)
    labels = event_labels(result.metadata)
    # "oía" has one vowel cluster o-i-a: two shared transitions.
    assert labels == [
        ("transition", "o", "i"),
        ("transition", "i", "a"),
    ]
    events = result.metadata["events"]
    # Overlap blends at the voiced boundary: second starts before first ends.
    assert events[1]["start"] < events[0]["end"]
    assert events[1]["overlap_before"] > 0.0
    assert events[1]["overlap_seconds"] == pytest.approx(events[1]["overlap_before"])
    total = sum(e["duration"] for e in events)
    assert events[-1]["end"] == pytest.approx(events[0]["start"] + total - events[1]["overlap_before"], abs=0.002)


def test_isolated_fallback_when_transition_missing(tone_bank_factory):
    bank_path = tone_bank_factory.create(
        [(v, v) for v in "aeiou"], name="Isolated Only", directory_name="isolated"
    )
    bank = load_bank(bank_path)
    result = render(bank, "oía", "es-ES", seed=3)
    labels = event_labels(result.metadata)
    assert labels == [
        ("isolated", "o", "o"),
        ("isolated", "i", "i"),
        ("isolated", "a", "a"),
    ]
    events = result.metadata["events"]
    # All three belong to one cluster and blend at voiced boundaries.
    assert events[1]["overlap_before"] > 0.0
    assert events[2]["overlap_before"] > 0.0


def test_word_clusters_are_separated_by_short_gaps(full_bank):
    bank = load_bank(full_bank)
    result = render(bank, "casa", "es-CO", seed=2)
    events = result.metadata["events"]
    assert event_labels(result.metadata) == [("isolated", "a", "a")] * 2
    assert events[1]["overlap_before"] == 0.0
    gap = events[1]["start"] - events[0]["end"]
    assert gap > 0.0
    dialect = DIALECTS["es-CO"]
    assert gap == pytest.approx(dialect.cluster_gap_ms / 1000.0, abs=0.002)


def test_missing_isolated_unit_raises_helpful_error(tone_bank_factory):
    bank_path = tone_bank_factory.create(
        [("a", "a")], name="Only A", directory_name="only_a"
    )
    bank = load_bank(bank_path)
    with pytest.raises(RenderError) as excinfo:
        render(bank, "hola", "es-CO", seed=1)
    msg = str(excinfo.value)
    assert "'o'" in msg
    assert "isolated" in msg.lower() or "from==to" in msg
    assert "Only A" in msg or "unit" in msg.lower()


def test_seed_is_deterministic_and_variation_is_subtle(full_bank):
    bank = load_bank(full_bank)
    a = render(bank, "hola mundo", "es-419", seed=7)
    b = render(bank, "hola mundo", "es-419", seed=7)
    c = render(bank, "hola mundo", "es-419", seed=8)
    assert np.array_equal(a.samples, b.samples)
    assert json.dumps(a.metadata, sort_keys=True) == json.dumps(b.metadata, sort_keys=True)
    # Different seed still renders the same plan and labels...
    assert event_labels(a.metadata) == event_labels(c.metadata)
    assert len(a.samples) != 0 and len(c.samples) != 0
    # ...but changes waveform subtly rather than identically.
    assert not np.array_equal(a.samples, c.samples)
    assert a.metadata["seed"] == 7
    assert c.metadata["seed"] == 8
    assert abs(len(a.samples) - len(c.samples)) / max(len(a.samples), 1) < 0.08
    # Subtle gain/duration jitter keeps overall loudness close.
    loudness_ratio = rms(a.samples) / max(rms(c.samples), 1e-9)
    assert 0.75 < loudness_ratio < 1.33


def test_question_has_rising_cadence(full_bank):
    bank = load_bank(full_bank)
    neutral = render(bank, "a", "es-419", seed=7)
    question = render(bank, "a?", "es-419", seed=7)
    assert neutral.metadata["sentences"][0]["type"] == "neutral"
    assert question.metadata["sentences"][0]["type"] == "question"

    def last_event_slice(result):
        ev = result.metadata["events"][-1]
        start = int(round(ev["start"] * 44100))
        end = int(round(ev["end"] * 44100))
        return result.samples[start:end]

    n_sig = last_event_slice(neutral)
    q_sig = last_event_slice(question)
    # windowed helper to measure early and late pitch of an event
    def band(seg, lo, hi):
        a = int(len(seg) * lo)
        b = int(len(seg) * hi)
        return seg[a:b]

    neutral_start = dominant_frequency(band(n_sig, 0.0, 0.35))
    neutral_end = dominant_frequency(band(n_sig, 0.65, 1.0))
    question_start = dominant_frequency(band(q_sig, 0.0, 0.35))
    question_end = dominant_frequency(band(q_sig, 0.65, 1.0))
    # Neutral falls, question rises within the final vowel.
    assert neutral_end < neutral_start * 0.98
    assert question_end > question_start * 1.05
    assert question_end > neutral_end * 1.05
    # Question final lengthening is audible too.
    assert question.metadata["events"][-1]["duration"] > neutral.metadata["events"][-1]["duration"]


def test_exclamation_is_louder_and_more_intense(full_bank):
    bank = load_bank(full_bank)
    neutral = render(bank, "a", "es-419", seed=7)
    exclaim = render(bank, "a!", "es-419", seed=7)
    assert exclaim.metadata["sentences"][0]["type"] == "exclamation"
    rms_neutral = rms(neutral.samples)
    rms_exclaim = rms(exclaim.samples)
    assert rms_exclaim > rms_neutral * 1.25
    # Exclamations are shorter/sharper than neutral final lengthening.
    assert exclaim.metadata["events"][-1]["duration"] < neutral.metadata["events"][-1]["duration"]


def test_comma_adds_pause_over_word_gap(full_bank):
    bank = load_bank(full_bank)
    plain = render(bank, "hola mundo", "es-CO", seed=5)
    comma = render(bank, "hola, mundo", "es-CO", seed=5)
    ev_plain = plain.metadata["events"]
    ev_comma = comma.metadata["events"]
    assert len(ev_plain) == len(ev_comma) == 4
    gap_plain = ev_plain[2]["start"] - ev_plain[1]["end"]
    gap_comma = ev_comma[2]["start"] - ev_comma[1]["end"]
    assert gap_comma > gap_plain + 0.08
    dialect = DIALECTS["es-CO"]
    assert gap_comma == pytest.approx(dialect.comma_pause_ms / 1000.0, abs=0.003)


def test_sentence_boundary_pause_and_multiple_sentences(full_bank):
    bank = load_bank(full_bank)
    result = render(bank, "hola. ¿qué tal?", "es-CO", seed=5)
    meta = result.metadata
    assert [s["type"] for s in meta["sentences"]] == ["neutral", "question"]
    ev = meta["events"]
    assert len(ev) == 4
    first_end = meta["sentences"][0]["end"]
    second_start = meta["sentences"][1]["start"]
    assert second_start - first_end == pytest.approx(DIALECTS["es-CO"].sentence_pause_ms / 1000.0, abs=0.003)


@pytest.mark.parametrize("code", list(DIALECTS))
def test_each_dialect_renders_and_is_recorded(full_bank, code):
    bank = load_bank(full_bank)
    result = render(bank, "hola", code, seed=11)
    assert result.metadata["dialect"] == code
    assert result.metadata["dialect_label"] == DIALECTS[code].label
    assert "stylized" in result.metadata["dialect_note"].lower()
    assert "not" in result.metadata["dialect_note"].lower()
    assert result.samples.size > 0


def test_all_dialects_produce_distinct_audio_and_rules(full_bank):
    bank = load_bank(full_bank)
    results = {code: render(bank, "hola", code, seed=7) for code in DIALECTS}
    hashes = {}
    for code, res in results.items():
        hashes[code] = res.samples.tobytes()
    assert len(set(hashes.values())) == len(DIALECTS)
    durations = [res.metadata["duration_seconds"] for res in results.values()]
    assert max(durations) > min(durations) * 1.03

    # Phonetic rules differ: English drops silent final -e, Spanish keeps it.
    en = render(bank, "make", "en", seed=2)
    es = render(bank, "make", "es-CO", seed=2)
    assert len(en.metadata["events"]) == 1
    assert len(es.metadata["events"]) == 2
    # Word-final y is a vowel in Spanish but skipped after a vowel in English.
    en_day = render(bank, "day", "en", seed=2)
    es_day = render(bank, "day", "es-CO", seed=2)
    assert len(en_day.metadata["events"]) == 1
    assert event_labels(es_day.metadata) == [("transition", "a", "i")]


def test_bank_dialect_metadata_flows_to_render_metadata(tone_bank_factory):
    meta_in = {"code": "es-CO", "notes": "Demo recordings", "speakers": 3}
    bank_path = tone_bank_factory.create(
        [(v, v) for v in "aeiou"],
        name="Meta Bank",
        directory_name="meta",
        dialect_metadata=meta_in,
    )
    bank = load_bank(bank_path)
    result = render(bank, "hola", "es-CO", seed=1)
    assert result.metadata["bank"]["dialect"] == meta_in
    assert result.metadata["generator"] == "vowel-crypt"


def test_missing_units_raise_render_error_for_transition_fallback(tone_bank_factory):
    # Bank has isolated a/e but a broken partial transition set; "aire" needs i/e.
    bank_path = tone_bank_factory.create(
        [("a", "a"), ("e", "e"), ("a", "e")],
        name="Partial",
        directory_name="partial",
    )
    bank = load_bank(bank_path)
    with pytest.raises(RenderError) as excinfo:
        render(bank, "aire", "es-419", seed=1)
    msg = str(excinfo.value)
    assert "'i'" in msg
    assert "word" in msg.lower() or "cluster" in msg.lower() or "isolated" in msg.lower()


def test_audio_normalization_of_mixed_input_formats(tmp_path, tone_bank_factory):
    # Build a bank mixing sample rates, stereo, 8-bit, and widths.
    bank_dir = tmp_path / "mixed"
    bank_dir.mkdir()
    labels = {}
    specs = [
        ("a", "a", 220.0, 8000, 1, False),
        ("e", "e", 247.0, 22050, 2, True),
        ("i", "i", 262.0, 48000, 3, False),
        ("o", "o", 294.0, 44100, 4, False),
        ("u", "u", 330.0, 11025, 2, False),
    ]
    units = []
    for frm, to, freq, rate, width, stereo in specs:
        body = make_tone(freq, freq, 0.25, rate)
        data = body[:, None] * 0.7 if stereo else body
        write_test_wav(bank_dir / f"{frm}.wav", data, rate, width)
        units.append(
            {"from": frm, "to": to, "file": f"{frm}.wav", "start": 0.0, "end": 0.25}
        )
    bank_path = bank_dir / "bank.json"
    bank_path.write_text(
        json.dumps({"version": 1, "name": "Mixed", "units": units}), encoding="utf-8"
    )
    bank = load_bank(bank_path)
    result = render(bank, "aeiou", "es-419", seed=4)
    assert result.metadata["sample_rate"] == 44100
    assert result.metadata["channels"] == 1
    assert result.samples.size == result.metadata["frames"]
    assert np.isfinite(result.samples).all()
    assert np.max(np.abs(result.samples)) <= 1.0
    assert rms(result.samples) > 0.01
    # Five isolated vowel events with equal-ish durations across formats.
    events = result.metadata["events"]
    assert len(events) == 5
    durations = [e["duration"] for e in events]
    assert max(durations) / min(durations) < 1.5


def test_output_wav_is_16bit_mono_at_44100(full_bank, tmp_path):
    bank = load_bank(full_bank)
    result = render(bank, "hola", "en", seed=7)
    out = tmp_path / "out.wav"
    save_wav(out, result.samples)
    data, rate, channels, width = read_test_wav(out)
    assert rate == 44100
    assert channels == 1
    assert width == 2
    assert abs(data.size - result.samples.size) <= 0
