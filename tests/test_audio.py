"""WAV decoding, downmixing, resampling, and writing tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vowel_crypt.audio import (
    SAMPLE_RATE,
    WavInfo,
    extract_unit,
    inspect_wav,
    load_wav_mono,
    resample_linear,
    write_wav,
)
from vowel_crypt.bank import Unit
from conftest import make_tone, read_test_wav, write_test_wav


def test_load_wav_mono_reads_16bit_mono(tmp_path):
    path = tmp_path / "tone.wav"
    source = make_tone(220.0, 220.0, 0.2, 22050)
    write_test_wav(path, source, 22050, 2)
    samples, rate = load_wav_mono(path)
    assert rate == 22050
    assert samples.ndim == 1
    assert samples.dtype == np.float64
    assert samples.size == int(round(0.2 * 22050))
    np.testing.assert_allclose(samples, source, atol=2e-4)


@pytest.mark.parametrize("sampwidth", [1, 2, 3, 4])
def test_load_wav_mono_handles_all_pcm_widths(tmp_path, sampwidth):
    path = tmp_path / f"w{sampwidth}.wav"
    source = make_tone(220.0, 220.0, 0.15, 16000)
    write_test_wav(path, source, 16000, sampwidth)
    samples, rate = load_wav_mono(path)
    assert rate == 16000
    tolerance = {1: 0.02, 2: 1e-3, 3: 5e-4, 4: 5e-4}[sampwidth]
    np.testing.assert_allclose(samples, source, atol=tolerance)


def test_load_wav_mono_downmixes_stereo(tmp_path):
    path = tmp_path / "stereo.wav"
    left = make_tone(220.0, 220.0, 0.2, 22050)
    right = make_tone(330.0, 330.0, 0.2, 22050)
    stereo = np.stack([left, right], axis=1)
    write_test_wav(path, stereo, 22050, 2)
    samples, rate = load_wav_mono(path)
    assert rate == 22050
    assert samples.shape == left.shape
    np.testing.assert_allclose(samples, (left + right) / 2.0, atol=1e-3)


def test_load_wav_mono_rejects_unsupported_channel_count(tmp_path):
    path = tmp_path / "three.wav"
    mono = make_tone(220.0, 220.0, 0.2, 22050)
    write_test_wav(path, np.stack([mono, mono, mono], axis=1), 22050, 2)
    with pytest.raises(ValueError, match="channel|mono|stereo"):
        load_wav_mono(path)


def test_load_wav_mono_rejects_non_wav(tmp_path):
    path = tmp_path / "bad.wav"
    path.write_bytes(b"definitely not audio")
    with pytest.raises(ValueError):
        load_wav_mono(path)


def test_load_wav_mono_rejects_empty_wav(tmp_path):
    path = tmp_path / "empty.wav"
    write_test_wav(path, np.zeros(0), 22050, 2)
    with pytest.raises(ValueError, match="empty|frame|sample"):
        load_wav_mono(path)


def test_inspect_wav_reports_format(tmp_path):
    path = tmp_path / "tone.wav"
    write_test_wav(path, np.zeros((4410, 2)), 22050, 2)
    info = inspect_wav(path)
    assert isinstance(info, WavInfo)
    assert info.sample_rate == 22050
    assert info.channels == 2
    assert info.sample_width == 2
    assert info.frames == 4410
    assert info.duration == pytest.approx(0.2)


def test_resample_linear_changes_length_and_preserves_pitch(tmp_path):
    source_rate = 22050
    source = make_tone(440.0, 440.0, 0.25, source_rate)
    resampled = resample_linear(source, source_rate, SAMPLE_RATE)
    expected = int(round(source.size * SAMPLE_RATE / source_rate))
    assert abs(resampled.size - expected) <= 1
    # Zero crossings per second should remain close to 440 Hz.
    zero_crossings = np.count_nonzero(np.diff(np.signbit(resampled)))
    measured = zero_crossings / 2.0 / (resampled.size / SAMPLE_RATE)
    assert 400.0 < measured < 480.0


def test_resample_linear_identity_returns_same_rate():
    source = make_tone(300.0, 300.0, 0.05, 16000)
    out = resample_linear(source, 16000, 16000)
    np.testing.assert_allclose(out, source)


def test_extract_unit_slices_seconds_and_resamples(tmp_path):
    path = tmp_path / "tone.wav"
    body = make_tone(220.0, 220.0, 0.2, 11025)
    samples = np.concatenate([np.zeros(11025 // 4), body, np.zeros(11025 // 4)])
    write_test_wav(path, samples, 11025, 2)
    unit = Unit(
        index=0,
        from_vowel="a",
        to_vowel="e",
        file="tone.wav",
        path=path.resolve(),
        start=0.25,
        end=0.45,
    )
    extracted = extract_unit(unit)
    assert extracted.dtype == np.float64
    assert abs(extracted.size - int(round(0.2 * SAMPLE_RATE))) <= 2
    assert np.isfinite(extracted).all()
    # Check dominant frequency on extracted audio.
    window = np.hanning(extracted.size)
    spectrum = np.abs(np.fft.rfft(extracted * window))
    freqs = np.fft.rfftfreq(extracted.size, 1.0 / SAMPLE_RATE)
    peak = freqs[int(np.argmax(spectrum[5:])) + 5]
    assert abs(peak - 220.0) < 8.0


def test_write_wav_roundtrip(tmp_path):
    path = tmp_path / "nested" / "out.wav"
    source = make_tone(180.0, 180.0, 0.1, SAMPLE_RATE)
    write_wav(path, source)
    assert path.exists()
    samples, rate, channels, width = read_test_wav(path)
    assert rate == SAMPLE_RATE
    assert channels == 1
    assert width == 2
    np.testing.assert_allclose(samples, source, atol=1e-3)


def test_write_wav_clips_out_of_range(tmp_path):
    path = tmp_path / "clip.wav"
    samples = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
    write_wav(path, samples)
    decoded, *_ = read_test_wav(path)
    assert decoded.min() >= -1.0
    assert decoded.max() <= 1.0
    assert decoded[0] < -0.99
    assert decoded[2] > 0.99
