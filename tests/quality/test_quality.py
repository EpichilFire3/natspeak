import json

import numpy as np
import pytest

from voice_ai.audio import write_wav
from voice_ai.contracts import Timing, WordSpan
from voice_ai.quality.accuracy import (
    alignment_error,
    onset_error_ms,
    pause_accuracy,
    pitch_error_cents,
    pitch_shift_accuracy,
)
from voice_ai.quality.clicks import detect_clicks
from voice_ai.quality.loudness import (
    check_loudness,
    check_peak,
    measure_lufs,
    normalise_loudness,
    true_peak_dbfs,
)
from voice_ai.quality.report import check_dir, write_report

SR = 24000


def sine(hz, seconds, sr=SR, amp=0.3, phase=0.0):
    return (amp * np.sin(2 * np.pi * hz * np.arange(int(seconds * sr)) / sr + phase)).astype(np.float32)


def pulses(f0, seconds, sr=SR):
    """A glottal-like pulse train with energy above 4 kHz in every period."""
    x = np.zeros(int(seconds * sr))
    x[:: int(sr / f0)] = 1.0
    kernel = np.exp(-np.arange(200) / 8.0) * np.cos(np.arange(200) * 0.8)
    return (0.3 * np.convolve(x, kernel)[: x.size]).astype(np.float32)


def fade_ends(x, sr=SR, fade_s=0.02):
    """Ramp the ends, since a tone cut off mid-cycle is itself a click."""
    n = int(fade_s * sr)
    y = x.copy()
    y[:n] *= np.linspace(0, 1, n, dtype=np.float32)
    y[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return y


def hard_join():
    return fade_ends(np.concatenate([sine(200, 0.5), sine(200, 0.5, phase=np.pi / 2)]))


def faded_join(fade_s=0.01):
    n = int(fade_s * SR)
    a, b = sine(200, 0.5), sine(200, 0.5, phase=np.pi / 2)
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    return fade_ends(np.concatenate([a[:-n], a[-n:] * (1 - ramp) + b[:n] * ramp, b[n:]]))


def test_hard_join_is_flagged_with_and_without_a_hint():
    assert not detect_clicks(hard_join(), SR, [0.5]).passed
    found = detect_clicks(hard_join(), SR)
    assert found.value == 1 and "0.5" in found.detail


def test_crossfaded_join_is_clean():
    assert detect_clicks(faded_join(), SR, [0.495]).passed


@pytest.mark.parametrize("f0", [80, 120, 250])
def test_voicing_is_not_a_click(f0):
    x = np.concatenate([np.zeros(SR // 4, np.float32), pulses(f0, 0.5), np.zeros(SR // 4, np.float32)])
    assert detect_clicks(x, SR).passed


def test_noise_burst_is_not_a_click_but_an_impulse_in_voicing_is():
    rng = np.random.default_rng(1)
    burst = (0.1 * rng.standard_normal(int(0.04 * SR))).astype(np.float32)
    gap = np.zeros(6000, np.float32)
    x = np.concatenate([gap, burst, 0.3 * pulses(120, 0.5), gap])
    assert detect_clicks(x, SR).passed
    x[12000] += 0.9
    assert not detect_clicks(x, SR).passed


def test_click_detector_handles_silence_and_tiny_input():
    assert detect_clicks(np.zeros(SR), SR).passed
    assert detect_clicks(np.zeros(3), SR).passed
    assert detect_clicks(np.zeros(0), SR).passed


def test_lufs_of_a_known_tone():
    # BS.1770: a 997 Hz full-scale sine reads -3.01 LUFS in one channel.
    assert measure_lufs(sine(997, 2, 48000, 1.0), 48000) == pytest.approx(-3.01, abs=0.1)


def test_true_peak_sees_between_samples():
    x = sine(SR / 4, 0.5, amp=1.0, phase=np.pi / 4)  # every sample lands at 0.707
    assert 20 * np.log10(np.abs(x).max()) == pytest.approx(-3.01, abs=0.01)
    assert true_peak_dbfs(x, SR) > -0.5


@pytest.mark.parametrize("x", [fade_ends(sine(200, 1, amp=0.01)), pulses(120, 2), fade_ends(sine(200, 0.2))])
def test_normalise_hits_both_targets(x):
    y = normalise_loudness(x, SR)
    assert y.dtype == np.float32 and y.shape == x.shape
    assert check_loudness(y, SR).passed
    assert check_peak(y, SR).passed
    assert detect_clicks(y, SR).passed


def test_silence_stays_silent_and_fails_loudness():
    y = normalise_loudness(np.zeros(SR), SR)
    assert not y.any()
    assert not check_loudness(y, SR).passed
    assert check_peak(y, SR).passed


def test_accuracy_tolerances():
    assert pause_accuracy(0.6, 0.63).passed
    assert not pause_accuracy(0.6, 0.631).passed
    assert pitch_shift_accuracy(3, 3.5).passed
    assert not pitch_shift_accuracy(3, 2.4).passed
    assert not pitch_shift_accuracy(3, float("nan")).passed


def _timing(bounds, words="ab"):
    return Timing(
        source="t",
        words=[
            WordSpan(text=w, start=s, end=e, char_start=i, char_end=i + 1)
            for i, (w, (s, e)) in enumerate(zip(words, bounds, strict=True))
        ],
    )


def test_alignment_error_uses_starts_and_ends():
    truth = _timing([(0.0, 1.0), (1.0, 2.0)])
    got = alignment_error(_timing([(0.01, 1.02), (1.03, 2.04)]), truth)
    assert got["median_ms"] == pytest.approx(25)
    assert got["p90_ms"] == pytest.approx(37)
    with pytest.raises(ValueError, match="counts differ"):
        alignment_error(_timing([(0, 1)], "a"), truth)
    with pytest.raises(ValueError, match="word 1 differs"):
        alignment_error(_timing([(0, 1), (1, 2)], "ax"), truth)


def test_pitch_error_ignores_unvoiced_and_accepts_contours():
    t = np.arange(4) / 100
    hz = np.array([0, 220, 220 * 2 ** (10 / 1200), 220 * 2 ** (30 / 1200)])
    assert pitch_error_cents(t, hz, 220)["median_cents"] == pytest.approx(10)
    assert pitch_error_cents(t, hz, lambda x: np.full_like(x, 220))["n_frames"] == 3
    assert pitch_error_cents(t, hz, hz)["median_cents"] == 0
    assert np.isnan(pitch_error_cents(t, np.zeros(4), 220)["median_cents"])


def test_onset_error():
    assert onset_error_ms([0.11, 0.48], [0.1, 0.5])["median_ms"] == pytest.approx(15)
    with pytest.raises(ValueError, match="counts differ"):
        onset_error_ms([1], [1, 2])


def test_report_round_trip(tmp_path):
    write_wav(tmp_path / "good.wav", normalise_loudness(pulses(120, 1), SR), SR)
    write_wav(tmp_path / "sub" / "bad.wav", hard_join(), SR)
    reports = check_dir(tmp_path)
    assert [r.subject for r in reports] == ["good.wav", "sub/bad.wav"]
    assert [r.passed for r in reports] == [True, False]
    js, md = write_report(reports, tmp_path / "out")
    assert json.loads(js.read_text())[1]["passed"] is False
    assert "FAIL" in md.read_text()
    with pytest.raises(FileNotFoundError):
        check_dir(tmp_path / "out")


@pytest.mark.parametrize("gap_ms", [4, 8, 12, 15, 20])
def test_two_close_clicks_do_not_hide_each_other(gap_ms):
    x = fade_ends(0.3 * pulses(120, 2))
    assert detect_clicks(x, SR).passed
    x[[SR, SR + gap_ms * SR // 1000]] += 0.5
    assert not detect_clicks(x, SR).passed
    assert not detect_clicks(x, SR, [1.0, 1.0 + gap_ms / 1000]).passed


def test_no_clicks_in_the_synthetic_test_set(tmp_path):
    from pathlib import Path

    from voice_ai.audio import read_wav
    from voice_ai.contracts import SynthRequest
    from voice_ai.providers.synthetic import SyntheticProvider
    from voice_ai.text.testset import load_testset

    speaker = SyntheticProvider(out_dir=tmp_path)
    items = load_testset(Path(__file__).resolve().parents[2] / "data" / "testset")
    assert len(items) == 45
    for i in items:
        model = speaker.models[0]
        r = SynthRequest(provider="synthetic", model=model, text=i.punctuated, language=i.language)
        assert detect_clicks(*read_wav(speaker.synth(r).audio_path)).passed, i.id


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_audio_fails_every_check(bad):
    x = sine(200, 1)
    x[5000] = bad
    for check in (check_loudness, check_peak, detect_clicks):
        assert not check(x, SR).passed


def test_folder_check_survives_bad_files(tmp_path):
    good = normalise_loudness(pulses(120, 1), SR)
    for name in "abc":
        write_wav(tmp_path / f"{name}.wav", good, SR)
    (tmp_path / "a.wav").write_bytes(b"junk")
    (tmp_path / "b.joins.json").write_text("[NaN]")
    assert [r.passed for r in check_dir(tmp_path)] == [False, False, True]
