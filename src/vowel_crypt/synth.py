"""Deterministic synthesis of speech-like mumbling from vowel transitions."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .audio import SAMPLE_RATE, load_wav_mono, slice_unit_samples
from .bank import Bank, Unit
from .dialects import Dialect, get_dialect
from .errors import RenderError
from .text import Cluster, Pause, Word, parse_text

GENERATOR = "vowel-crypt"
RENDER_FORMAT_VERSION = 1

# Gap labels used while planning.
_OVERLAP = "overlap"
_CLUSTER_GAP = "cluster_gap"
_WORD_GAP = "word_gap"
_COMMA_PAUSE = "comma_pause"
_SENTENCE_PAUSE = "sentence_pause"
_FALLBACK = "fallback"
_FALLBACK_PULSE_SCALE = 0.35
_FALLBACK_MAX_SECONDS = 0.08


@dataclass
class _RawEvent:
    unit: Unit
    kind: str
    from_vowel: str
    to_vowel: str
    sentence_index: int
    word_index: int
    cluster_index: int
    word_text: str
    duration_samples: int
    gain_db: float
    pitch_tilt: float
    is_first_in_word: bool
    is_first_in_sentence: bool
    preceding: str | None
    fallback: bool = False


@dataclass
class _PlannedEvent:
    raw: _RawEvent
    start_sample: int
    overlap_before_samples: int = 0
    overlap_after_samples: int = 0
    gap_before_samples: int = 0
    sentence_start_sample: int = 0
    sentence_end_sample: int = 0
    is_last_in_sentence: bool = False

    @property
    def duration_samples(self) -> int:
        return self.raw.duration_samples

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.raw.duration_samples


@dataclass
class RenderResult:
    """Rendered mono float samples plus JSON-serializable render metadata."""

    samples: np.ndarray
    metadata: dict[str, Any]


@dataclass
class _AudioCache:
    raw: dict[Path, tuple[np.ndarray, int]] = field(default_factory=dict)
    resampled: dict[int, np.ndarray] = field(default_factory=dict)

    def get_raw(self, unit: Unit) -> tuple[np.ndarray, int]:
        cached = self.raw.get(unit.path)
        if cached is None:
            cached = load_wav_mono(unit.path)
            self.raw[unit.path] = cached
        return cached

    def get_resampled(self, unit: Unit) -> np.ndarray:
        cached = self.resampled.get(unit.index)
        if cached is None:
            samples, rate = self.get_raw(unit)
            cached = slice_unit_samples(unit, samples, rate, SAMPLE_RATE)
            self.resampled[unit.index] = cached
        return cached


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    span = edge1 - edge0
    if span <= 0:
        return np.ones_like(x, dtype=np.float64)
    t = np.clip((x - edge0) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _choose_cluster_specs(
    cluster: Cluster,
    bank: Bank,
) -> list[tuple[str, str, str, bool]]:
    """Choose transition labels where available and isolated fallbacks otherwise."""
    vowels = cluster.vowels
    if cluster.fallback:
        return [(_FALLBACK, vowels[0], vowels[0], True)]
    count = len(vowels)
    transitions = [
        vowels[i] != vowels[i + 1] and bool(bank.units_for(vowels[i], vowels[i + 1]))
        for i in range(count - 1)
    ]
    covered = [False] * count
    for i, available in enumerate(transitions):
        if available:
            covered[i] = True
            covered[i + 1] = True
    specs: list[tuple[str, str, str, bool]] = []
    for i in range(count):
        if i < count - 1 and transitions[i]:
            specs.append(("transition", vowels[i], vowels[i + 1], False))
        elif not covered[i]:
            specs.append(("isolated", vowels[i], vowels[i], False))
    return specs


def _missing_isolated_error(
    bank: Bank, vowel: str, word_text: str, cluster_vowels: tuple[str, ...]
) -> RenderError:
    cluster = "".join(cluster_vowels)
    return RenderError(
        f"bank '{bank.name}' cannot render word '{word_text}' (cluster '{cluster}'): "
        f"missing isolated unit '{vowel}'->'{vowel}' (from==to fallback). "
        f"Add a unit with from==to=={vowel!r} or provide transitions covering every vowel."
    )


def _plan_events(
    bank: Bank,
    parsed,
    dialect: Dialect,
    seed: int,
    cache: _AudioCache,
) -> tuple[list[_PlannedEvent], list[dict[str, Any]]]:
    """Plan unit choices, durations, gaps, and sample-accurate event timing."""
    rng = random.Random(seed)
    planned: list[_PlannedEvent] = []
    sentence_records: list[dict[str, Any]] = []

    def gap_samples(relation: str) -> int:
        mapping = {
            _CLUSTER_GAP: dialect.cluster_gap_ms,
            _WORD_GAP: dialect.word_gap_ms,
            _COMMA_PAUSE: dialect.comma_pause_ms,
            _SENTENCE_PAUSE: dialect.sentence_pause_ms,
        }
        return int(round(mapping[relation] / 1000.0 * SAMPLE_RATE))

    for sentence in parsed.sentences:
        sentence_events: list[_RawEvent] = []
        word_index = -1
        previous_word_exists = False
        pending_pause = False
        words_text: list[str] = []

        for token in sentence.tokens:
            if isinstance(token, Pause):
                pending_pause = True
                continue
            if not isinstance(token, Word):
                continue
            word_index += 1
            words_text.append(token.text)
            word_event_count = 0

            for cluster_index, cluster in enumerate(token.clusters):
                specs = _choose_cluster_specs(cluster, bank)
                for spec_index, (kind, from_vowel, to_vowel, is_fallback) in enumerate(specs):
                    options = bank.units_for(from_vowel, to_vowel)
                    if not options:
                        raise _missing_isolated_error(
                            bank, from_vowel, token.text, cluster.vowels
                        )
                    unit = options[rng.randrange(len(options))]
                    source = cache.get_resampled(unit)
                    duration_jitter = 1.0 + rng.uniform(
                        -dialect.jitter_duration, dialect.jitter_duration
                    )
                    gain_jitter = rng.uniform(
                        -dialect.jitter_gain_db, dialect.jitter_gain_db
                    )
                    pitch_tilt = rng.uniform(-dialect.jitter_pitch, dialect.jitter_pitch)

                    is_first_in_word = word_event_count == 0
                    stress = (
                        dialect.stress_boost if is_first_in_word else dialect.unstressed_reduction
                    )
                    duration_samples = max(
                        2,
                        int(
                            round(
                                source.size
                                * dialect.duration_scale
                                * stress
                                * duration_jitter
                            )
                        ),
                    )
                    if is_fallback:
                        duration_samples = max(
                            2,
                            min(
                                duration_samples,
                                int(round(source.size * _FALLBACK_PULSE_SCALE)),
                                int(round(_FALLBACK_MAX_SECONDS * SAMPLE_RATE)),
                            ),
                        )
                    gain_db = dialect.base_gain_db(sentence.kind) + gain_jitter
                    if is_first_in_word:
                        gain_db += 0.4
                    if is_fallback:
                        gain_db -= 2.5
                        pitch_tilt = 0.0
                    is_first_in_sentence = not sentence_events
                    if is_first_in_sentence and sentence.kind == "exclamation":
                        gain_db += 1.2

                    if is_first_in_sentence:
                        preceding: str | None = None
                    elif spec_index > 0:
                        preceding = _OVERLAP
                    elif cluster_index > 0:
                        preceding = _CLUSTER_GAP
                    elif previous_word_exists:
                        preceding = _COMMA_PAUSE if pending_pause else _WORD_GAP
                    else:
                        preceding = _WORD_GAP

                    sentence_events.append(
                        _RawEvent(
                            unit=unit,
                            kind=kind,
                            from_vowel=from_vowel,
                            to_vowel=to_vowel,
                            sentence_index=sentence.index,
                            word_index=word_index,
                            cluster_index=cluster_index,
                            word_text=token.text,
                            duration_samples=duration_samples,
                            gain_db=gain_db,
                            pitch_tilt=pitch_tilt,
                            is_first_in_word=is_first_in_word,
                            is_first_in_sentence=is_first_in_sentence,
                            preceding=preceding,
                            fallback=is_fallback,
                        )
                    )
                    word_event_count += 1

            previous_word_exists = True
            pending_pause = False

        if not sentence_events:
            continue

        last_raw = sentence_events[-1]
        last_raw.duration_samples = max(
            2,
            int(
                round(
                    last_raw.duration_samples
                    * dialect.final_lengthening(sentence.kind)
                )
            ),
        )
        last_raw.gain_db += {
            "neutral": -0.8,
            "question": 0.8,
            "exclamation": 0.0,
        }[sentence.kind]

        sentence_first_index = len(planned)
        for raw in sentence_events:
            planned.append(
                _PlannedEvent(
                    raw=raw,
                    start_sample=0,
                    sentence_start_sample=0,
                    sentence_end_sample=0,
                )
            )

        # Place this sentence's events using the global previous event if any.
        has_global_previous = sentence_first_index > 0
        sentence_start_sample = 0
        for local_index, event in enumerate(planned[sentence_first_index:]):
            raw = event.raw
            if local_index == 0:
                if has_global_previous:
                    prev = planned[sentence_first_index - 1]
                    gap = gap_samples(_SENTENCE_PAUSE)
                    event.gap_before_samples = gap
                    event.start_sample = prev.end_sample + gap
                else:
                    event.start_sample = 0
            else:
                prev = planned[sentence_first_index + local_index - 1]
                relation = raw.preceding
                if relation == _OVERLAP:
                    overlap = min(
                        int(round(dialect.overlap_ms / 1000.0 * SAMPLE_RATE)),
                        int(0.35 * prev.duration_samples),
                        int(0.35 * event.duration_samples),
                    )
                    if min(prev.duration_samples, event.duration_samples) >= 3:
                        overlap = max(1, overlap)
                    else:
                        overlap = 0
                    event.overlap_before_samples = overlap
                    prev.overlap_after_samples = overlap
                    event.start_sample = prev.end_sample - overlap
                else:
                    gap = gap_samples(relation or _CLUSTER_GAP)
                    event.gap_before_samples = gap
                    event.start_sample = prev.end_sample + gap
            if local_index == 0:
                sentence_start_sample = event.start_sample

        sentence_last = planned[-1]
        sentence_end_sample = sentence_last.end_sample
        for event in planned[sentence_first_index:]:
            event.sentence_start_sample = sentence_start_sample
            event.sentence_end_sample = sentence_end_sample
        planned[-1].is_last_in_sentence = True
        event_indices = list(range(sentence_first_index, len(planned)))
        for idx in event_indices[:-1]:
            planned[idx].is_last_in_sentence = False

        sentence_records.append(
            {
                "index": sentence.index,
                "type": sentence.kind,
                "start": round(sentence_start_sample / SAMPLE_RATE, 6),
                "end": round(sentence_end_sample / SAMPLE_RATE, 6),
                "word_count": len(words_text),
                "words": words_text,
                "event_indices": event_indices,
            }
        )

    return planned, sentence_records


def _synthesize_event(
    event: _PlannedEvent,
    source: np.ndarray,
    dialect: Dialect,
    sentence_type: str,
) -> np.ndarray:
    """Resample one unit with a time-varying pitch contour and gain envelope."""
    output_size = max(2, event.duration_samples)
    source_size = source.size
    if source_size < 2:
        source = np.repeat(source[:1] if source_size else np.zeros(1), 2)

    y = (np.arange(output_size, dtype=np.float64) + 0.5) / output_size
    sentence_length = max(1, event.sentence_end_sample - event.sentence_start_sample)
    x_start = (event.start_sample - event.sentence_start_sample) / sentence_length
    x_end = (event.end_sample - event.sentence_start_sample) / sentence_length
    x = x_start + (x_end - x_start) * y

    pitch = 1.0 - dialect.pitch_decline * x
    if event.is_last_in_sentence:
        if sentence_type == "question":
            pitch = pitch + dialect.question_rise * _smoothstep(
                dialect.question_rise_start, 1.0, y
            )
        elif sentence_type == "exclamation":
            pitch = pitch - dialect.exclamation_fall * y
        else:
            pitch = pitch - dialect.neutral_fall * y
    if event.raw.is_first_in_sentence and sentence_type == "exclamation":
        pitch = pitch + dialect.exclamation_onset * np.power(1.0 - y, 1.5)
    pitch = pitch + event.raw.pitch_tilt * (2.0 * y - 1.0)
    pitch = np.maximum(pitch, 0.35)
    shape = pitch / float(np.mean(pitch))

    if source_size == 2 or output_size == 2:
        positions = np.linspace(0.0, source_size - 1.0, output_size)
    else:
        steps = shape[:-1]
        cumulative = np.concatenate(([0.0], np.cumsum(steps)))
        cumulative /= cumulative[-1]
        positions = (source_size - 1.0) * cumulative
    warped = np.interp(positions, np.arange(source_size, dtype=np.float64), source)

    overlap_before = min(event.overlap_before_samples, output_size // 2)
    overlap_after = min(event.overlap_after_samples, output_size // 2)
    if overlap_before > 0:
        angles = (np.arange(overlap_before, dtype=np.float64) + 0.5) / overlap_before * (
            math.pi / 2.0
        )
        warped[:overlap_before] *= np.sin(angles)
    else:
        fade_in = min(int(round(0.003 * SAMPLE_RATE)), output_size // 4)
        if fade_in > 0:
            warped[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float64)
    if overlap_after > 0:
        angles = (np.arange(overlap_after, dtype=np.float64) + 0.5) / overlap_after * (
            math.pi / 2.0
        )
        warped[-overlap_after:] *= np.cos(angles)
    else:
        fade_out = min(int(round(0.006 * SAMPLE_RATE)), output_size // 4)
        if fade_out > 0:
            warped[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float64)

    gain = 10.0 ** (event.raw.gain_db / 20.0)
    warped *= gain
    return warped


def render(bank: Bank, text: str, dialect: str | Dialect = "en", seed: int = 0) -> RenderResult:
    """Render text with a validated bank and dialect preset deterministically."""
    if isinstance(dialect, Dialect):
        dialect_obj = dialect
    else:
        try:
            dialect_obj = get_dialect(dialect)
        except ValueError as exc:
            raise RenderError(str(exc)) from exc
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RenderError(f"seed must be an integer (got {seed!r})")

    parsed = parse_text(text, dialect_obj)
    cache = _AudioCache()
    planned, sentence_records = _plan_events(bank, parsed, dialect_obj, seed, cache)
    if not planned:
        raise RenderError("no vowel events could be planned from the input text")

    last_end = planned[-1].end_sample
    tail_samples = int(round(dialect_obj.tail_ms / 1000.0 * SAMPLE_RATE))
    total_frames = max(1, last_end + tail_samples)
    output = np.zeros(total_frames, dtype=np.float64)

    sentence_types = {
        record["index"]: record["type"] for record in sentence_records
    }

    for event in planned:
        source = cache.get_resampled(event.raw.unit)
        audio = _synthesize_event(
            event,
            source,
            dialect_obj,
            sentence_types[event.raw.sentence_index],
        )
        start = event.start_sample
        end = start + audio.size
        if end > output.size:
            output = np.concatenate(
                (output, np.zeros(end - output.size, dtype=np.float64))
            )
        output[start:end] += audio

    if not np.isfinite(output).all():
        raise RenderError("internal error: non-finite samples were produced")
    peak = float(np.max(np.abs(output)))
    if peak > 0.98:
        output *= 0.98 / peak

    events_metadata: list[dict[str, Any]] = []
    for index, event in enumerate(planned):
        raw = event.raw
        unit = raw.unit
        event_metadata = {
            "index": index,
            "kind": raw.kind,
            "from": raw.from_vowel,
            "to": raw.to_vowel,
            "sentence": raw.sentence_index,
            "word": raw.word_index,
            "cluster": raw.cluster_index,
            "word_text": raw.word_text,
            "file": unit.file,
            "unit_start": unit.start,
            "unit_end": unit.end,
            "unit": {
                "index": unit.index,
                "file": unit.file,
                "start": unit.start,
                "end": unit.end,
            },
            "start": round(event.start_sample / SAMPLE_RATE, 6),
            "end": round(event.end_sample / SAMPLE_RATE, 6),
            "duration": round(event.duration_samples / SAMPLE_RATE, 6),
            "overlap_before": round(event.overlap_before_samples / SAMPLE_RATE, 6),
            "overlap_seconds": round(event.overlap_before_samples / SAMPLE_RATE, 6),
            "overlap_after": round(event.overlap_after_samples / SAMPLE_RATE, 6),
            "gap_before": round(event.gap_before_samples / SAMPLE_RATE, 6),
            "gain_db": round(raw.gain_db, 4),
        }
        if raw.fallback:
            event_metadata["fallback"] = True
            event_metadata["approximation"] = "neutral_pulse"
        events_metadata.append(event_metadata)

    duration_seconds = total_frames / float(SAMPLE_RATE)
    metadata: dict[str, Any] = {
        "generator": GENERATOR,
        "render_version": RENDER_FORMAT_VERSION,
        "seed": seed,
        "dialect": dialect_obj.code,
        "dialect_label": dialect_obj.label,
        "dialect_description": dialect_obj.description,
        "dialect_note": dialect_obj.note,
        "bank": {
            "name": bank.name,
            "version": bank.version,
            "dialect": bank.dialect_metadata,
        },
        "text": text,
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "sample_width_bits": 16,
        "frames": int(total_frames),
        "duration_seconds": duration_seconds,
        "duration": duration_seconds,
        "sentences": sentence_records,
        "events": events_metadata,
    }
    return RenderResult(samples=output, metadata=metadata)
