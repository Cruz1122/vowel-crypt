"""Shared test helpers and synthetic vowel-bank fixtures."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest

VOWEL_FREQS = {"a": 220.0, "e": 247.0, "i": 262.0, "o": 294.0, "u": 330.0}


def write_test_wav(
    path: Path,
    samples: np.ndarray,
    sample_rate: int = 44100,
    sampwidth: int = 2,
) -> None:
    """Write float samples (n,) mono or (n, channels) to a PCM WAV file."""
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    channels = data.shape[1]
    peak = max(1, 2 ** (8 * sampwidth - 1) - 1)
    if sampwidth == 1:
        ints = np.clip(np.round(data * 127.0 + 128.0), 0, 255).astype(np.uint8)
        raw = ints.tobytes()
    elif sampwidth == 2:
        ints = np.clip(np.round(data * 32767.0), -32768, 32767).astype("<i2")
        raw = ints.tobytes()
    elif sampwidth == 3:
        ints = np.clip(np.round(data * 8388607.0), -8388608, 8388607).astype(np.int32)
        flat = ints.reshape(-1)
        out = np.empty((flat.size, 3), dtype=np.uint8)
        out[:, 0] = flat & 0xFF
        out[:, 1] = (flat >> 8) & 0xFF
        out[:, 2] = (flat >> 16) & 0xFF
        raw = out.tobytes()
    elif sampwidth == 4:
        ints = np.clip(np.round(data * 2147483647.0), -2147483648, 2147483647).astype("<i4")
        raw = ints.tobytes()
    else:
        raise ValueError(f"unsupported sampwidth {sampwidth}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def read_test_wav(path: Path) -> tuple[np.ndarray, int, int, int]:
    """Read a PCM WAV as float mono samples plus (sample_rate, channels, sampwidth)."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 1:
        ints = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        data = (ints - 128.0) / 128.0
    elif sampwidth == 2:
        ints = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        data = ints / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints >= 0x800000, ints - 0x1000000, ints)
        data = ints.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        ints = np.frombuffer(raw, dtype="<i4").astype(np.float64)
        data = ints / 2147483648.0
    else:
        raise ValueError(f"unsupported sampwidth {sampwidth}")
    data = data.reshape(-1, channels)
    return data.mean(axis=1), rate, channels, sampwidth


def dominant_frequency(samples: np.ndarray, sample_rate: int = 44100) -> float:
    """Return the strongest spectral peak between 80 and 1200 Hz."""
    seg = np.asarray(samples, dtype=np.float64)
    seg = seg - seg.mean()
    if seg.size < 8:
        return 0.0
    window = np.hanning(seg.size)
    spectrum = np.abs(np.fft.rfft(seg * window))
    freqs = np.fft.rfftfreq(seg.size, 1.0 / sample_rate)
    mask = (freqs >= 80.0) & (freqs <= 1200.0)
    return float(freqs[mask][int(np.argmax(spectrum[mask]))])


def rms(samples: np.ndarray) -> float:
    data = np.asarray(samples, dtype=np.float64)
    return float(np.sqrt(np.mean(data * data))) if data.size else 0.0


def make_tone(
    freq_from: float,
    freq_to: float | None,
    seconds: float,
    sample_rate: int = 44100,
    amplitude: float = 0.35,
) -> np.ndarray:
    n = int(round(seconds * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    target = freq_from if freq_to is None else freq_to
    if freq_from == target:
        phase = 2.0 * math.pi * freq_from * t
    else:
        sweep = (target - freq_from) / max(seconds, 1e-9)
        phase = 2.0 * math.pi * (freq_from * t + 0.5 * sweep * t * t)
    return amplitude * np.sin(phase)


class ToneBankFactory:
    """Build synthetic banks with tone-based vowel recordings."""

    def __init__(self, root: Path):
        self.root = root

    def create(
        self,
        labels: list[tuple[str, str]] | None = None,
        *,
        name: str = "Tone Test Bank",
        directory_name: str = "tone_bank",
        sample_rate: int = 44100,
        sampwidth: int = 2,
        duration: float = 0.25,
        dialect_metadata=None,
        lead: float = 0.05,
        trail: float = 0.05,
        subdir: str = "recordings",
    ) -> Path:
        labels = labels if labels is not None else [(v, v) for v in "aeiou"]
        bank_dir = self.root / directory_name
        rec_dir = bank_dir / subdir
        rec_dir.mkdir(parents=True, exist_ok=True)
        units = []
        for index, (frm, to) in enumerate(labels):
            freq_a = VOWEL_FREQS[frm]
            freq_b = VOWEL_FREQS[to]
            body = make_tone(freq_a, freq_b, duration, sample_rate)
            padding = np.zeros(int(round(lead * sample_rate)))
            tail = np.zeros(int(round(trail * sample_rate)))
            samples = np.concatenate([padding, body, tail])
            filename = f"rec_{index:02d}_{frm}_{to}.wav"
            write_test_wav(rec_dir / filename, samples, sample_rate, sampwidth)
            units.append(
                {
                    "from": frm,
                    "to": to,
                    "file": f"{subdir}/{filename}",
                    "start": lead,
                    "end": lead + duration,
                }
            )
        payload = {"version": 1, "name": name, "units": units}
        if dialect_metadata is not None:
            payload["dialect"] = dialect_metadata
        bank_path = bank_dir / "bank.json"
        bank_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return bank_path


@pytest.fixture
def tone_bank_factory(tmp_path: Path):
    factory = ToneBankFactory(tmp_path)
    return factory


@pytest.fixture
def full_bank(tone_bank_factory: ToneBankFactory) -> Path:
    """Bank with all isolated vowels and all ordered transitions."""
    labels = [(v, v) for v in "aeiou"]
    labels += [(a, b) for a in "aeiou" for b in "aeiou" if a != b]
    return tone_bank_factory.create(labels, name="Full Tone Bank")
