"""Degrade a clip the way a phone line does, the same way every time.

Order: resample, band-limit, put the speech back to its level, add noise, apply the line's gain, code and
decode, lose packets.

What this leaves out: echo, automatic gain control, jitter, and the concealment real receivers apply to a lost
packet. A lost packet is 20 ms of silence here, which is harsher than most real calls.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy.signal import fftconvolve, firwin, kaiserord, resample_poly

from natspeak.analysis.measures import _mono
from natspeak.analysis.spans import active_level_dbfs

from .noise import NOISES, make_noise

PACKET_S = 0.020
_TRANSITION_HZ = 150.0  # width of the band filter's slope; the cutoffs are its -6 dB points
_STOP_DB = 60.0
_ULAW_CLIP, _ULAW_BIAS = 8158, 33  # on the 14-bit scale mu-law works in; their sum stays under 2^13


class CodecUnavailable(RuntimeError):
    """The codec needs an ffmpeg that is missing or was built without it. The message names the fix."""


@dataclass(frozen=True)
class _FfmpegCodec:
    encoder: str
    container: str
    options: tuple[str, ...]
    rates: tuple[int, ...]
    delay: int = 0  # samples of lookahead that the decoder leaves in


_FFMPEG = {
    "gsm": _FfmpegCodec("libgsm", "gsm", (), (8000,)),
    "amr-nb": _FfmpegCodec("libopencore_amrnb", "amr", ("-b:a", "12.2k"), (8000,), delay=40),
    "opus": _FfmpegCodec("libopus", "ogg", ("-b:a", "16k", "-application", "voip", "-frame_duration", "20"),
                         (8000, 12000, 16000, 24000, 48000)),
}
CODECS = ("mulaw", "alaw", *_FFMPEG)


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    sample_rate: int = 8000
    band_hz: tuple[float, float] | None = (300, 3400)  # None: only the resampling limits the band
    codec: str | None = None  # one of CODECS
    noise: str = "none"  # or one of noise.NOISES
    snr_db: float | None = None  # required with noise
    packet_loss: float = 0.0  # share of the 20 ms frames
    gain_db: float = 0.0  # of the whole line, before the codec; below 0 is a quieter line
    seed: int = 0

    def __post_init__(self):
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.band_hz is not None and not 0 < self.band_hz[0] < self.band_hz[1] < self.sample_rate / 2:
            raise ValueError(f"band_hz {self.band_hz} does not fit below half of {self.sample_rate} Hz")
        if self.codec is not None and self.codec not in CODECS:
            raise ValueError(f"unknown codec {self.codec!r}; choose from {', '.join(CODECS)}")
        if self.codec in _FFMPEG and self.sample_rate not in _FFMPEG[self.codec].rates:
            rates = ", ".join(map(str, _FFMPEG[self.codec].rates))
            raise ValueError(f"codec {self.codec} runs at {rates} Hz, not {self.sample_rate}")
        if self.noise != "none":
            if self.noise not in NOISES:
                raise ValueError(f"unknown noise {self.noise!r}; choose from none, {', '.join(NOISES)}")
            if self.snr_db is None or not np.isfinite(self.snr_db):
                raise ValueError(f"noise {self.noise!r} needs a finite snr_db")
        if not 0 <= self.packet_loss <= 1:
            raise ValueError(f"packet_loss must be from 0 to 1, got {self.packet_loss}")
        if not (np.isfinite(self.gain_db) and self.gain_db <= 0):
            raise ValueError(f"gain_db must be finite and not above 0, got {self.gain_db}")


PRESETS = {
    s.name: s
    for s in (
        ChannelSpec("wideband", sample_rate=16000, band_hz=None),
        ChannelSpec("phone", codec="mulaw"),
        ChannelSpec("phone_noisy", codec="mulaw", noise="babble", snr_db=10.0),
        ChannelSpec("phone_bad", codec="mulaw", noise="street", snr_db=5.0, packet_loss=0.03),
        # 20 dB down is assumed, not measured on a call. No noise is added, so only codec resolution is lost:
        # a recogniser that sets its own input level may not notice.
        ChannelSpec("phone_quiet", codec="mulaw", gain_db=-20.0),
    )
}


# G.711, on int16 samples


def mulaw_encode(pcm: np.ndarray) -> np.ndarray:
    x = np.asarray(pcm, dtype=np.int32) >> 2  # mu-law sees 14 bits
    mag = np.minimum(np.abs(x), _ULAW_CLIP) + _ULAW_BIAS
    exponent = np.frexp(mag)[1] - 6  # mag is in [2^(exponent+5), 2^(exponent+6))
    mantissa = (mag >> (exponent + 1)) & 0x0F
    return (~(np.where(x < 0, 0x80, 0) | exponent << 4 | mantissa) & 0xFF).astype(np.uint8)


def mulaw_decode(code: np.ndarray) -> np.ndarray:
    u = ~np.asarray(code, dtype=np.int32) & 0xFF
    mag = (((((u & 0x0F) << 1) + _ULAW_BIAS) << (u >> 4 & 7)) - _ULAW_BIAS) << 2
    return np.where(u & 0x80, -mag, mag).astype(np.int16)


def alaw_encode(pcm: np.ndarray) -> np.ndarray:
    x = np.asarray(pcm, dtype=np.int32) >> 3  # A-law sees 13 bits
    mag = np.where(x < 0, -x - 1, x)
    exponent = np.maximum(np.frexp(mag)[1] - 5, 0)
    mantissa = (mag >> np.maximum(exponent, 1)) & 0x0F
    return ((exponent << 4 | mantissa) ^ np.where(x < 0, 0x55, 0xD5)).astype(np.uint8)


def alaw_decode(code: np.ndarray) -> np.ndarray:
    a = np.asarray(code, dtype=np.int32) ^ 0x55
    exponent = a >> 4 & 7
    mag = ((a & 0x0F) << 4) + np.where(exponent > 0, 0x108, 8)
    mag = mag << np.maximum(exponent - 1, 0)
    return np.where(a & 0x80, mag, -mag).astype(np.int16)


def _ffmpeg(args: list[str], data: bytes, codec: str) -> bytes:
    exe = shutil.which("ffmpeg")  # looked up on every call: it may be installed while we run
    if exe is None:
        raise CodecUnavailable(
            f"codec {codec!r} needs the ffmpeg program, which is not on PATH. "
            "Fix: sudo apt install ffmpeg (or use codec 'mulaw' or 'alaw', which need nothing)"
        )
    done = subprocess.run(
        [exe, "-hide_banner", "-loglevel", "error", "-threads", "1", *args], input=data, capture_output=True,
        timeout=120,
    )
    if done.returncode:
        error = done.stderr.decode(errors="replace").strip()
        if "Unknown encoder" in error:
            raise CodecUnavailable(
                f"this ffmpeg ({exe}) was built without {_FFMPEG[codec].encoder}, which codec {codec!r} "
                "needs. Fix: on Ubuntu, sudo apt install libavcodec-extra; elsewhere use a fuller build"
            )
        raise RuntimeError(f"ffmpeg failed on codec {codec!r}: {error[-500:]}")
    return done.stdout


def _through_ffmpeg(pcm: np.ndarray, sr: int, codec: str) -> np.ndarray:
    c = _FFMPEG[codec]
    raw = ["-f", "s16le", "-ar", str(sr), "-ac", "1"]
    coded = _ffmpeg([*raw, "-i", "pipe:0", "-c:a", c.encoder, *c.options, "-f", c.container, "pipe:1"],
                    pcm.astype("<i2").tobytes(), codec)
    return np.frombuffer(_ffmpeg(["-f", c.container, "-i", "pipe:0", *raw, "pipe:1"], coded, codec), "<i2")


def _code(x: np.ndarray, sr: int, codec: str) -> np.ndarray:
    """Through the codec and back, same length. Loud clips get headroom first, so the codec never clips."""
    gain = min(1.0, 0.98 / max(np.abs(x).max(initial=0.0), 1e-9))
    pcm = np.round(x * gain * 32767).astype(np.int16)
    if codec == "mulaw":
        out = mulaw_decode(mulaw_encode(pcm))
    elif codec == "alaw":
        out = alaw_decode(alaw_encode(pcm))
    else:
        out = _through_ffmpeg(pcm, sr, codec)[_FFMPEG[codec].delay :][: len(x)]
        out = np.pad(out, (0, len(x) - len(out)))
    return out / 32767 / gain


def _band_limit(x: np.ndarray, sr: int, band: tuple[float, float]) -> np.ndarray:
    """Linear-phase band-pass with its delay removed, so timings made on the clean clip still hold."""
    taps, beta = kaiserord(_STOP_DB, _TRANSITION_HZ / (sr / 2))
    h = firwin(taps | 1, band, pass_zero=False, window=("kaiser", beta), fs=sr)
    return fftconvolve(x, h)[len(h) // 2 :][: len(x)]


def simulate(audio: np.ndarray, sr: int, spec: ChannelSpec) -> tuple[np.ndarray, int]:
    """Pass a clip through the channel; returns (float32 audio, spec.sample_rate).

    - The same input and spec always give the same output. The noise and the lost frames depend only on the
      seed and the clip's length, so two renderings of equal length meet the same line.
    - The speech keeps the active level it came in with, moved only by gain_db. Noise comes on top, so peaks
      can pass 1.0: write the result as float, or scale it before converting to PCM16.
    - snr_db is the speech's active level (pauses left out) over the noise's RMS across the whole clip, both
      inside the channel's band. A 300 to 3400 Hz line therefore carries hum as its upper harmonics.
    - packet_loss silences round(share * frames) frames, picked at random; a clip too short to
      lose one loses none.
    """
    x = _mono(audio)
    if x.size == 0:
        return np.zeros(0, dtype=np.float32), spec.sample_rate
    level = active_level_dbfs(x, sr)
    rate = spec.sample_rate
    if rate != sr:
        div = gcd(rate, sr)
        x = resample_poly(x, rate // div, sr // div)
    if spec.band_hz is not None:
        x = _band_limit(x, rate, spec.band_hz)
    now = active_level_dbfs(x, rate)
    if np.isfinite(level) and np.isfinite(now):
        x = x * 10 ** ((level - now) / 20)

    if spec.noise != "none":
        if not (np.isfinite(level) and np.isfinite(now)):
            raise ValueError("the clip is silent in the channel's band, so no SNR can be set")
        noise = make_noise(spec.noise, len(x), rate, spec.seed)
        if spec.band_hz is not None:
            noise = _band_limit(noise, rate, spec.band_hz)
        rms = np.sqrt(np.mean(noise**2))
        x = x + noise * 10 ** ((level - spec.snr_db) / 20) / max(rms, 1e-12)
    if spec.gain_db:
        x = x * 10 ** (spec.gain_db / 20)
    if spec.codec is not None:
        x = _code(x, rate, spec.codec)
    if spec.packet_loss:
        frame = round(PACKET_S * rate)
        n_frames = int(np.ceil(len(x) / frame))
        rng = np.random.default_rng([spec.seed, 1_000])  # a stream of its own, apart from the noise's
        lost = rng.choice(n_frames, round(spec.packet_loss * n_frames), replace=False)
        x = np.where(np.isin(np.arange(len(x)) // frame, lost), 0.0, x)
    return x.astype(np.float32), rate
