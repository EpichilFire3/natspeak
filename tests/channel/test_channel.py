"""The phone-line simulator against properties that can be measured from its output."""

import importlib
import shutil
import subprocess
import warnings
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from voice_ai.analysis.spans import active_level_dbfs
from voice_ai.channel import PRESETS, ChannelSpec, CodecUnavailable, simulate
from voice_ai.channel.noise import NOISES, make_noise
from voice_ai.channel.sim import _FFMPEG, PACKET_S, alaw_decode, alaw_encode, mulaw_decode, mulaw_encode
from voice_ai.contracts import SynthRequest
from voice_ai.providers.synthetic import SyntheticProvider

ALL_INT16 = np.arange(-32768, 32768).astype(np.int16)


@pytest.fixture(scope="module")
def speech():
    r = SyntheticProvider().render(SynthRequest(
        provider="synthetic", model="synthetic-v1", language="en-IN",
        text="Your parcel costs four hundred rupees. Call nine eight, seven six, five four before evening.",
    ))
    return r.audio, r.sr


def rms_db(x):
    return 10 * np.log10(np.mean(np.asarray(x, dtype=np.float64) ** 2))


def band_db(x, sr, lo, hi):
    """Power between two frequencies, in dB."""
    power = np.abs(np.fft.rfft(np.asarray(x, dtype=np.float64) * np.hanning(len(x)))) ** 2
    hz = np.fft.rfftfreq(len(x), 1 / sr)
    return 10 * np.log10(power[(hz >= lo) & (hz < hi)].mean() + 1e-30)


def test_band_limits_measured_on_a_flat_spectrum():
    x = 0.1 * np.random.default_rng(1).standard_normal(24000 * 5)
    y, sr = simulate(x, 24000, ChannelSpec("band"))
    assert sr == 8000 and len(y) == 8000 * 5
    middle = band_db(y, sr, 1000, 2000)
    for lo, hi in ((400, 600), (3000, 3300)):
        assert abs(band_db(y, sr, lo, hi) - middle) < 1.0
    for lo, hi in ((10, 200), (3500, 3990)):
        assert band_db(y, sr, lo, hi) < middle - 50
    # -6 dB at each cutoff
    assert -9 < band_db(y, sr, 290, 310) - middle < -3
    assert -9 < band_db(y, sr, 3390, 3410) - middle < -3


def test_wideband_keeps_what_the_phone_loses():
    x = 0.1 * np.random.default_rng(1).standard_normal(24000 * 5)
    y, sr = simulate(x, 24000, PRESETS["wideband"])
    assert sr == 16000
    assert abs(band_db(y, sr, 5000, 7000) - band_db(y, sr, 1000, 2000)) < 1.0
    assert abs(band_db(y, sr, 50, 200) - band_db(y, sr, 1000, 2000)) < 1.5


@pytest.mark.parametrize("snr", [20.0, 10.0, 0.0])
@pytest.mark.parametrize("noise", list(NOISES))
@pytest.mark.parametrize("base", ["wideband", "phone"])
def test_achieved_snr(speech, base, noise, snr):
    spec = PRESETS[base]
    clean, sr = simulate(*speech, spec)
    noisy, _ = simulate(*speech, replace(spec, noise=noise, snr_db=snr))
    assert active_level_dbfs(clean, sr) - rms_db(noisy - clean) == pytest.approx(snr, abs=1.0)


@pytest.mark.parametrize("preset", ["wideband", "phone"])
@pytest.mark.parametrize("gain", [1.0, 0.05, 1.9])
def test_speech_level_is_preserved(speech, preset, gain):
    audio, sr = speech
    out, out_sr = simulate(audio * gain, sr, PRESETS[preset])
    assert active_level_dbfs(out, out_sr) == pytest.approx(active_level_dbfs(audio * gain, sr), abs=0.3)


def test_a_quiet_line_is_the_phone_line_20_db_down_before_the_codec(speech):
    quiet, sr = simulate(*speech, PRESETS["phone_quiet"])
    phone, _ = simulate(*speech, PRESETS["phone"])
    assert active_level_dbfs(phone, sr) - active_level_dbfs(quiet, sr) == pytest.approx(20.0, abs=0.3)
    # The codec meets the quiet signal: this is not the phone clip turned down afterwards.
    assert not np.allclose(quiet, phone * 0.1, atol=1e-6)
    with pytest.raises(ValueError, match="gain_db"):
        ChannelSpec("louder", gain_db=3.0)


def test_filters_do_not_shift_the_audio(speech):
    wide, _ = simulate(*speech, replace(PRESETS["wideband"], sample_rate=8000))
    phone, _ = simulate(*speech, PRESETS["phone"])
    assert np.correlate(phone, wide, "full").argmax() == len(wide) - 1


@pytest.mark.parametrize("loss", [0.03, 0.1, 0.5, 1.0])
def test_packet_loss_fraction(loss):
    x = 0.1 * np.random.default_rng(1).standard_normal(8000 * 10)
    y, sr = simulate(x, 8000, ChannelSpec("lossy", packet_loss=loss))
    frames = y.reshape(-1, round(PACKET_S * sr))
    silent = (frames == 0).all(axis=1)
    assert silent.mean() == pytest.approx(loss, abs=0.5 / len(frames) + 1e-9)
    kept, _ = simulate(x, 8000, ChannelSpec("whole"))
    assert np.array_equal(frames[~silent], kept.reshape(frames.shape)[~silent])


@pytest.mark.parametrize("preset", list(PRESETS))
def test_deterministic(speech, preset):
    a, _ = simulate(*speech, PRESETS[preset])
    b, _ = simulate(*speech, PRESETS[preset])
    assert a.dtype == np.float32 and np.isfinite(a).all()
    assert np.array_equal(a, b)
    if preset in ("phone_noisy", "phone_bad"):
        assert not np.array_equal(a, simulate(*speech, replace(PRESETS[preset], seed=1))[0])


@pytest.mark.parametrize("kind", list(NOISES))
def test_noise_is_seeded_with_unit_rms(kind):
    a, b, c = (make_noise(kind, 12000, 8000, seed) for seed in (3, 3, 4))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.sqrt(np.mean(a**2)) == pytest.approx(1.0)


def test_noise_spectra():
    n, sr = 8000 * 20, 8000
    pink = make_noise("pink", n, sr)
    assert band_db(pink, sr, 200, 400) - band_db(pink, sr, 1600, 3200) == pytest.approx(9.0, abs=1.0)
    hum = make_noise("hum", n, sr)
    assert band_db(hum, sr, 49, 51) > band_db(hum, sr, 60, 90) + 60
    babble = make_noise("babble", n, sr)
    assert band_db(babble, sr, 200, 1000) > band_db(babble, sr, 2500, 3900) + 10
    street = make_noise("street", n, sr)
    assert band_db(street, sr, 30, 150) > band_db(street, sr, 1000, 3000) + 15


def test_mulaw_round_trip_error():
    back = mulaw_decode(mulaw_encode(ALL_INT16)).astype(int)
    # Half of a quantiser step is at most 1/32 of the biased value; the last 4 units are the 14-bit rounding.
    assert (np.abs(back - ALL_INT16) <= (np.abs(ALL_INT16.astype(int)) + 132) / 32 + 4).all()


def test_alaw_round_trip_error():
    back = alaw_decode(alaw_encode(ALL_INT16)).astype(int)
    assert (np.abs(back - ALL_INT16) <= np.maximum(np.abs(ALL_INT16.astype(int)) / 32, 8) + 8).all()


def test_g711_matches_the_standard_library():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        audioop = importlib.import_module("audioop")
    pcm = ALL_INT16.tobytes()
    every_code = np.arange(256, dtype=np.uint8)
    assert mulaw_encode(ALL_INT16).tobytes() == audioop.lin2ulaw(pcm, 2)
    assert alaw_encode(ALL_INT16).tobytes() == audioop.lin2alaw(pcm, 2)
    assert mulaw_decode(every_code).tobytes() == audioop.ulaw2lin(every_code.tobytes(), 2)
    assert alaw_decode(every_code).tobytes() == audioop.alaw2lin(every_code.tobytes(), 2)


@pytest.mark.parametrize("codec", ["mulaw", "alaw"])
def test_g711_noise_is_low(speech, codec):
    clean, _ = simulate(*speech, ChannelSpec("clean"))
    coded, _ = simulate(*speech, ChannelSpec("coded", codec=codec))
    assert rms_db(clean) - rms_db(coded - clean) > 35


@pytest.mark.parametrize("codec", ["gsm", "amr-nb", "opus"])
def test_missing_ffmpeg_names_the_fix(speech, codec, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(CodecUnavailable, match="apt install ffmpeg"):
        simulate(*speech, ChannelSpec("coded", codec=codec))


@lru_cache
def ffmpeg_encoders():
    exe = shutil.which("ffmpeg")
    if exe is None:
        return frozenset()
    listed = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True)
    return frozenset(line.split()[1] for line in listed.stdout.splitlines() if len(line.split()) > 1)


def can_encode(codec):
    """A pytest param that is skipped, with the reason, when this ffmpeg has no encoder for the codec."""
    encoder = _FFMPEG[codec].encoder
    missing = encoder not in ffmpeg_encoders()
    why = f"no ffmpeg on PATH with the encoder {encoder}"
    return pytest.param(codec, marks=[pytest.mark.ffmpeg, pytest.mark.skipif(missing, reason=why)])


def test_missing_encoder_names_the_fix(speech, monkeypatch, tmp_path):
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\necho \"Unknown encoder 'libopencore_amrnb'\" >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    with pytest.raises(CodecUnavailable, match="built without libopencore_amrnb.*libavcodec-extra"):
        simulate(*speech, ChannelSpec("coded", codec="amr-nb"))


@pytest.mark.parametrize("codec", [can_encode(c) for c in ("gsm", "amr-nb", "opus")])
def test_ffmpeg_codecs(speech, codec):
    spec = ChannelSpec("coded", codec=codec)
    clean, sr = simulate(*speech, ChannelSpec("clean"))
    coded, _ = simulate(*speech, spec)
    assert len(coded) == len(clean) and not np.array_equal(coded, clean)
    assert np.array_equal(coded, simulate(*speech, spec)[0])
    assert abs(active_level_dbfs(coded, sr) - active_level_dbfs(clean, sr)) < 1.5
    lag = np.correlate(coded, clean, "full").argmax() - (len(clean) - 1)
    assert abs(lag) / sr < 0.002


@pytest.mark.parametrize("bad", [
    {"codec": "mp3"}, {"noise": "rain", "snr_db": 5.0}, {"noise": "white"}, {"packet_loss": 1.5},
    {"band_hz": (300, 4100)}, {"codec": "gsm", "sample_rate": 16000}, {"sample_rate": 0},
])
def test_bad_specs_are_refused(bad):
    with pytest.raises(ValueError):
        ChannelSpec("bad", **bad)


def test_silence_and_empty_clips():
    silent = np.zeros(8000)
    assert not simulate(silent, 8000, PRESETS["phone"])[0].any()
    with pytest.raises(ValueError, match="silent"):
        simulate(silent, 8000, PRESETS["phone_noisy"])
    assert simulate(np.zeros(0), 8000, PRESETS["phone_bad"])[0].size == 0
