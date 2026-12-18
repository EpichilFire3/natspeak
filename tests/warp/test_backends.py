import numpy as np
import pytest
from scipy.signal import resample_poly

from voice_ai.analysis.measures import f0_track
from voice_ai.contracts import WarpBackend
from voice_ai.warp import get_backend

SR = 24_000


@pytest.fixture(params=["world", "psola"])
def backend(request):
    return get_backend(request.param)


def pulse_train(f0=140.0, seconds=1.0, pad=0.2):
    """Harmonics of f0 with a formant-like peak near 800 Hz, between two stretches of silence."""
    t = np.arange(int(seconds * SR)) / SR
    k = np.arange(1, int(5000 / f0))
    amp = 1 / k + 2 * np.exp(-(((k * f0 - 800) / 200) ** 2))
    x = (amp[:, None] * np.cos(2 * np.pi * k[:, None] * f0 * t)).sum(0)
    x *= np.clip(np.minimum(t, seconds - t) / 0.02, 0, 1) * 0.3 / np.abs(x).max()
    z = np.zeros(int(pad * SR))
    return np.concatenate([z, x, z]).astype(np.float32)


def median_f0(y):
    _, hz = f0_track(y, SR)
    return np.median(hz[hz > 0])


def sound_length(y):
    loud = np.flatnonzero(np.abs(y) > 0.1 * np.abs(y).max())
    return (loud[-1] - loud[0]) / SR


def test_protocol_and_identity(backend):
    assert isinstance(backend, WarpBackend)
    x = pulse_train()
    y = backend.resynthesise(backend.analyse(x, SR), [], [])
    assert y.dtype == np.float32 and len(y) == len(x)
    assert median_f0(y) == pytest.approx(140, rel=0.01)
    assert np.sqrt(np.mean(y**2)) == pytest.approx(np.sqrt(np.mean(x**2)), rel=0.15)
    assert np.abs(y[: int(0.15 * SR)]).max() < 0.01  # silence stays silent


@pytest.mark.parametrize("st", [-4, 4])
def test_shift_moves_pitch_and_keeps_formants(backend, st):
    x = pulse_train()
    y = backend.resynthesise(backend.analyse(x, SR), [], [(0.0, st)])
    assert 12 * np.log2(median_f0(y) / 140) == pytest.approx(st, abs=0.1)
    freqs = np.fft.rfftfreq(len(y), 1 / SR)
    band = (freqs > 500) & (freqs < 1300)
    centre = [
        np.sum(freqs[band] * p[band]) / np.sum(p[band]) for p in (np.abs(np.fft.rfft(v)) ** 2 for v in (x, y))
    ]
    assert centre[1] == pytest.approx(centre[0], rel=0.08)  # a 4 st formant shift would be 26%


def test_piecewise_time_map(backend):
    x = pulse_train()
    y = backend.resynthesise(backend.analyse(x, SR), [(0.0, 0.0), (0.2, 0.2), (1.2, 1.5), (1.4, 1.7)], [])
    assert len(y) == round(1.7 * SR)
    assert sound_length(y) == pytest.approx(sound_length(x) * 1.3, abs=0.02)
    assert median_f0(y) == pytest.approx(140, rel=0.01)


def test_state_is_reusable(backend):
    state = backend.analyse(pulse_train(), SR)
    backend.resynthesise(state, [], [(0.0, 3.0)])
    assert median_f0(backend.resynthesise(state, [], [])) == pytest.approx(140, rel=0.01)


def test_f0_edit_is_anchored_on_source_time(backend):
    """Two notes: the edit on the second half must land there after the first half is stretched."""
    x = pulse_train()
    y = backend.resynthesise(
        backend.analyse(x, SR), [(0.0, 0.0), (0.7, 1.4), (1.4, 2.1)], [(0.69, 0.0), (0.71, 4.0)]
    )
    times, hz = f0_track(y, SR)
    first = np.median(hz[(times > 0.6) & (times < 1.3) & (hz > 0)])
    second = np.median(hz[(times > 1.5) & (times < 1.85) & (hz > 0)])
    assert first == pytest.approx(140, rel=0.01)
    assert 12 * np.log2(second / first) == pytest.approx(4, abs=0.1)


def test_silence_stays_unvoiced():
    from voice_ai.warp.world_backend import WorldBackend

    x = pulse_train(pad=0.5) + np.random.default_rng(0).normal(0, 3e-5, int(2.0 * SR)).astype(np.float32)
    state = WorldBackend().analyse(x, SR)
    times = np.arange(len(state.f0)) * 0.005
    assert not state.f0[(times < 0.47) | (times > 1.53)].any()
    voiced = state.f0[(times > 0.55) & (times < 1.45)]
    assert voiced.all() and np.allclose(voiced, 140, rtol=0.02)


@pytest.mark.parametrize(
    "bad", [[(0.0, 0.0), (0.5, 0.5), (0.4, 0.6)], [(0.0, 0.0), (0.5, 0.0)], [(0.0, 0.0), (9.0, 9.0)]]
)
def test_bad_time_maps_are_refused(backend, bad):
    with pytest.raises(ValueError):
        backend.resynthesise(backend.analyse(pulse_train(), SR), bad, [])


def test_bad_input_is_refused(backend):
    with pytest.raises(ValueError):
        backend.analyse(np.zeros((100, 2)), SR)
    with pytest.raises(ValueError):
        get_backend("nope")


def test_output_is_repeatable(backend):
    """Needs noise as well as voicing: Praat's unvoiced overlap-add is random unless seeded."""
    x = pulse_train() + np.random.default_rng(0).normal(0, 0.01, int(1.4 * SR)).astype(np.float32)
    time_map = [(0.0, 0.0), (1.4, 1.8)]
    state = backend.analyse(x, SR)
    first = backend.resynthesise(state, time_map, [])
    assert np.array_equal(first, backend.resynthesise(state, time_map, []))
    assert np.array_equal(first, backend.resynthesise(backend.analyse(x, SR), time_map, []))


@pytest.mark.parametrize("sr", [8000, 12000])
def test_low_sample_rates_keep_their_voicing(backend, sr):
    x = resample_poly(pulse_train(), sr, SR).astype(np.float32)
    y = backend.resynthesise(backend.analyse(x, sr), [], [(0.0, 3.0)])
    assert len(y) == len(x)
    (_, before), (_, after) = f0_track(x, sr), f0_track(y, sr)
    assert np.mean(after > 0) == pytest.approx(np.mean(before > 0), abs=0.05)
    assert 12 * np.log2(np.median(after[after > 0]) / 140) == pytest.approx(3, abs=0.1)
