"""WAV inspection, normalization, resampling, and writing helpers."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .bank import Unit

SAMPLE_RATE = 44100
SUPPORTED_SAMPLE_WIDTHS = (1, 2, 3, 4)
SUPPORTED_CHANNELS = (1, 2)
OUTPUT_SAMPLE_WIDTH = 2


@dataclass(frozen=True)
class WavInfo:
    """Basic PCM WAV properties used by bank validation and rendering."""

    sample_rate: int
    channels: int
    sample_width: int
    frames: int

    @property
    def duration(self) -> float:
        return self.frames / float(self.sample_rate)


def _audio_problem(path: Path, detail: str) -> ValueError:
    return ValueError(f"invalid WAV audio file '{path}': {detail}")


def _check_pcm_params(
    path: Path,
    *,
    sample_rate: int,
    channels: int,
    sample_width: int,
    frames: int,
    comptype: str,
) -> None:
    if comptype != "NONE":
        raise _audio_problem(path, f"compressed WAV encoding '{comptype}' is not supported")
    if channels not in SUPPORTED_CHANNELS:
        raise _audio_problem(
            path, f"{channels} channels found; only mono (1) or stereo (2) WAV files are supported"
        )
    if sample_width not in SUPPORTED_SAMPLE_WIDTHS:
        raise _audio_problem(
            path,
            f"sample width {sample_width} bytes is not supported; use 8, 16, 24, or 32-bit PCM",
        )
    if sample_rate <= 0:
        raise _audio_problem(path, f"invalid sample rate {sample_rate}")
    if frames <= 0:
        raise _audio_problem(path, "WAV file is empty (0 audio frames)")


def inspect_wav(path: str | Path) -> WavInfo:
    """Read and validate a PCM WAV header without loading its samples."""
    file_path = Path(path)
    try:
        with wave.open(str(file_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frames = wf.getnframes()
            comptype = wf.getcomptype()
    except (wave.Error, OSError, EOFError) as exc:
        raise _audio_problem(file_path, str(exc)) from exc
    _check_pcm_params(
        file_path,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        frames=frames,
        comptype=comptype,
    )
    return WavInfo(
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        frames=frames,
    )


def _decode_pcm(raw: bytes, sample_width: int, channels: int) -> np.ndarray:
    if sample_width == 1:
        values = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        data = (values - 128.0) / 128.0
    elif sample_width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        data = values / 32768.0
    elif sample_width == 3:
        bytes3 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = bytes3[:, 0] | (bytes3[:, 1] << 8) | (bytes3[:, 2] << 16)
        values = np.where(values >= 0x800000, values - 0x1000000, values)
        data = values.astype(np.float64) / 8388608.0
    elif sample_width == 4:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float64)
        data = values / 2147483648.0
    else:  # pragma: no cover - guarded by _check_pcm_params
        raise ValueError(f"unsupported sample width {sample_width}")
    return data.reshape(-1, channels)


def load_wav_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Decode a PCM WAV, downmix stereo to mono, and return float64 samples plus rate."""
    file_path = Path(path)
    info = inspect_wav(file_path)
    try:
        with wave.open(str(file_path), "rb") as wf:
            raw = wf.readframes(info.frames)
    except (wave.Error, OSError, EOFError) as exc:
        raise _audio_problem(file_path, str(exc)) from exc
    frames = _decode_pcm(raw, info.sample_width, info.channels)
    if frames.shape[0] == 0:
        raise _audio_problem(file_path, "WAV file is empty (0 audio frames)")
    mono = frames.mean(axis=1) if info.channels > 1 else frames[:, 0]
    return np.ascontiguousarray(mono, dtype=np.float64), info.sample_rate


def resample_linear(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample a mono signal with linear interpolation, preserving duration."""
    data = np.asarray(samples, dtype=np.float64)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError(f"sample rates must be positive (got {source_rate} and {target_rate})")
    if source_rate == target_rate:
        return data.copy()
    if data.size == 0:
        return data.copy()
    output_size = max(1, int(round(data.size * target_rate / float(source_rate))))
    if data.size == 1:
        return np.full(output_size, float(data[0]), dtype=np.float64)
    old_positions = np.arange(data.size, dtype=np.float64)
    new_positions = np.linspace(0.0, data.size - 1.0, output_size, dtype=np.float64)
    return np.interp(new_positions, old_positions, data).astype(np.float64)


def slice_unit_samples(
    unit: "Unit",
    samples: np.ndarray,
    source_rate: int,
    target_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Slice a validated unit's [start, end] span and resample it to target_rate."""
    data = np.asarray(samples, dtype=np.float64)
    start_index = int(round(unit.start * source_rate))
    end_index = int(round(unit.end * source_rate))
    start_index = max(0, min(start_index, data.size))
    end_index = max(start_index, min(end_index, data.size))
    segment = data[start_index:end_index]
    if segment.size == 0:
        raise ValueError(
            f"unit {unit.index} ({unit.file} {unit.start}-{unit.end}s) selects no audio samples"
        )
    return resample_linear(segment, source_rate, target_rate)


def extract_unit(unit: "Unit", target_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load a unit recording and return its sliced, normalized mono audio."""
    samples, source_rate = load_wav_mono(unit.path)
    return slice_unit_samples(unit, samples, source_rate, target_rate)


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write mono 16-bit PCM WAV from float samples in [-1, 1]."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError(f"expected mono samples with shape (n,), got shape {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError("refusing to write non-finite samples")
    clipped = np.clip(data, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(file_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(OUTPUT_SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
