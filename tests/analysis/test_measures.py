"""Measures against signals whose answers are known by construction."""

import numpy as np
import pytest
from scipy.signal import lfilter

from natspeak.analysis.measures import f0_track, find_pauses, measure_clip

SR = 24000


def voice(f0, seconds, sr=SR, amp=0.3):
    """A glottal pulse train through three formants. f0 is a number or a function of time."""
    t = np.arange(int(seconds * sr)) / sr
    hz = np.full_like(t, f0) if np.isscalar(f0) else f0(t)
    phase = np.cumsum(hz) / sr
    x = (np.diff(np.floor(phase), prepend=0) > 0).astype(float)
    x = lfilter([1], [1, -0.95], x)
    for formant, bandwidth in ((650, 80), (1100, 90), (2500, 120)):
        r = np.exp(-np.pi * bandwidth / sr)
        x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * formant / sr), r * r], x)
    return amp * x / np.abs(x).max()


def silence(seconds, sr=SR):
    return np.zeros(int(seconds * sr))


@pytest.mark.parametrize("gap", [0.2, 0.3, 0.6, 1.2])
@pytest.mark.parametrize("sr", [16000, 24000, 44100])
def test_pause_position_and_length(gap, sr):
    x = np.concatenate([voice(150, 0.5, sr), silence(gap, sr), voice(150, 0.5, sr)])
    ((a, b),) = find_pauses(x, sr)
    assert a == pytest.approx(0.5, abs=0.02)
    assert b == pytest.approx(0.5 + gap, abs=0.01)


def test_edge_silence_is_not_a_pause():
    x = np.concatenate([silence(0.8), voice(150, 0.5), silence(0.8)])
    assert find_pauses(x, SR) == []
    m = measure_clip(x, SR)
    assert m["speech_s"] == pytest.approx(0.5, abs=0.03)
    assert m["duration_s"] == pytest.approx(2.1)


def test_short_gap_is_not_a_pause():
    x = np.concatenate([voice(150, 0.4), silence(0.1), voice(150, 0.4)])
    assert find_pauses(x, SR) == []
    assert len(find_pauses(x, SR, min_s=0.05)) == 1


def test_pauses_do_not_depend_on_level():
    x = np.concatenate([voice(150, 0.5), silence(0.4), voice(150, 0.5)])
    assert np.allclose(find_pauses(x, SR), find_pauses(x * 0.02, SR), atol=0.005)


def test_pause_with_background_noise():
    rng = np.random.default_rng(0)
    x = np.concatenate([voice(150, 0.5), silence(0.4), voice(150, 0.5)])
    x = x + rng.normal(0, 0.003, len(x))
    ((a, b),) = find_pauses(x, SR)
    assert b - a == pytest.approx(0.4, abs=0.03)


def test_click_does_not_split_a_pause():
    gap = silence(0.6)
    gap[len(gap) // 2] = 0.9
    ((a, b),) = find_pauses(np.concatenate([voice(150, 0.5), gap, voice(150, 0.5)]), SR)
    assert b - a == pytest.approx(0.6, abs=0.03)


@pytest.mark.parametrize("f0", [75, 100, 140, 210, 300, 400])
def test_f0_without_octave_errors(f0):
    _, hz = f0_track(voice(f0, 1.0), SR)
    voiced = hz[hz > 0]
    assert voiced.size > 0.8 * hz.size
    cents = 1200 * np.abs(np.log2(voiced / f0))
    assert np.median(cents) < 10
    assert np.mean(cents > 600) == 0


def test_f0_of_a_sine():
    t = np.arange(SR) / SR
    _, hz = f0_track(0.3 * np.sin(2 * np.pi * 220 * t), SR)
    assert np.median(hz[hz > 0]) == pytest.approx(220, rel=0.005)


def test_noise_and_silence_are_unvoiced():
    noise = np.random.default_rng(1).normal(0, 0.1, SR)
    _, hz = f0_track(noise, SR)
    assert np.mean(hz > 0) < 0.1
    assert f0_track(silence(1), SR)[1].size == 0


def test_f0_range_of_a_glide():
    m = measure_clip(voice(lambda t: 120 * 2 ** (t * 12 / 12), 1.0), SR)  # one octave in 1 s
    assert m["f0_range_st"] == pytest.approx(0.9 * 12, abs=0.6)


@pytest.mark.parametrize("slope", [-10.0, 0.0, 12.0, 20.0])
def test_final_slope(slope):
    final = voice(lambda t: 160 * 2 ** (slope * t / 12), 0.25)
    x = np.concatenate([voice(160, 0.6), silence(0.2), final, silence(0.3)])
    m = measure_clip(x, SR)
    assert m["final_slope_st_s"] == pytest.approx(slope, abs=2.0)


def test_rate_uses_phonated_time():
    x = np.concatenate([voice(150, 1.0), silence(1.0), voice(150, 1.0)])
    assert measure_clip(x, SR, n_syllables=10)["rate_syl_s"] == pytest.approx(5.0, rel=0.03)
    assert np.isnan(measure_clip(x, SR)["rate_syl_s"])


def test_level_ignores_silence():
    x = voice(150, 1.0)
    padded = np.concatenate([x, silence(2.0), x])
    want = 10 * np.log10(np.mean(x**2))
    assert measure_clip(padded, SR)["level_dbfs"] == pytest.approx(want, abs=0.3)
    assert measure_clip(padded * 0.5, SR)["level_dbfs"] == pytest.approx(want - 6.02, abs=0.3)


@pytest.mark.parametrize("n", [0, 10, SR])
def test_empty_and_silent_clips(n):
    m = measure_clip(np.zeros(n, dtype=np.float32), SR, n_syllables=5)
    assert m["pause_count"] == 0
    assert np.isnan(m["f0_median_hz"]) and np.isnan(m["rate_syl_s"])


def test_cut_off():
    x = np.concatenate([voice(150, 0.5), silence(0.2), voice(150, 0.5)])
    assert measure_clip(x, SR)["cut_off"] == 1
    assert measure_clip(np.concatenate([x, silence(0.1)]), SR)["cut_off"] == 0
    fade = np.ones(len(x))
    fade[-1200:] = np.linspace(1, 0, 1200) ** 2
    assert measure_clip(x * fade, SR)["cut_off"] == 0
