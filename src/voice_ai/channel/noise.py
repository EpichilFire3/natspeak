"""Seeded background noises, all generated: nothing here is sampled from a recording.

Every generator returns `n` samples with an RMS of 1; the caller sets the level.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from math import gcd

import numpy as np
from scipy.signal import resample_poly

MAINS_HZ = 50.0

# Eight talkers saying different things: (language, semitones, pace, text). Fictional; needs_native_review.
_BABBLE = (
    ("hi-IN", -4.0, 1.00, "आज बाज़ार में बहुत भीड़ है, हम थोड़ी देर बाद चलेंगे।"),
    ("hi-IN", 5.0, 1.15, "चाय ठंडी हो रही है, जल्दी से नीचे आ जाओ।"),
    ("mr-IN", -1.0, 0.95, "उद्या सकाळी लवकर निघायचं आहे, सामान आत्ताच भरून ठेव."),
    ("mr-IN", 7.0, 1.10, "पाऊस थांबला की आपण बागेत फिरायला जाऊ."),
    ("en-IN", -6.0, 1.05, "The lift is not working today, so please take the stairs near the back gate."),
    ("en-IN", 3.0, 0.90, "I kept the blue umbrella on the table, did anybody move it after lunch?"),
    ("hi-IN", 1.0, 1.20, "गाड़ी स्टेशन के बाहर खड़ी है, पीछे वाले रास्ते से आना।"),
    ("en-IN", 8.0, 1.00, "We can finish the painting on Sunday if the walls are dry by then."),
)


def _shaped(
    n: int, sr: int, rng: np.random.Generator, gain: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Gaussian noise with the amplitude spectrum gain(hz)."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    return np.fft.irfft(spectrum * gain(np.fft.rfftfreq(n, 1 / sr)), n)


def white(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n)


def pink(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Power falls 3 dB per octave above 20 Hz."""
    return _shaped(n, sr, rng, lambda hz: 1 / np.sqrt(np.maximum(hz, 20.0)))


def hum(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """50 Hz mains and its harmonics up to 2 kHz, the odd ones stronger."""
    t = np.arange(n) / sr
    out = np.zeros(n)
    for k in range(1, 41):
        if k * MAINS_HZ < sr / 2:
            level = (1.0 if k % 2 else 0.4) / k
            out += level * np.sin(2 * np.pi * k * MAINS_HZ * t + rng.uniform(0, 2 * np.pi))
    return out


@lru_cache(maxsize=1)
def _talkers() -> tuple[tuple[np.ndarray, ...], int]:
    from voice_ai.contracts import SynthRequest
    from voice_ai.providers.synthetic import SyntheticProvider

    voices = []
    for language, pitch, pace, text in _BABBLE:
        r = SyntheticProvider().render(SynthRequest(
            provider="synthetic", model="synthetic-v1", language=language, text=text,
            params={"pitch": pitch, "pace": pace},
        ))
        voices.append(r.audio.astype(np.float64) / np.sqrt(np.mean(r.audio.astype(np.float64) ** 2)))
    return tuple(voices), r.sr


def babble(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Eight synthetic talkers, each looped from a random point and at a random distance (0 to -6 dB)."""
    voices, voice_sr = _talkers()
    div = gcd(sr, voice_sr)
    need = int(np.ceil(n * voice_sr / sr)) + 1
    mix = np.zeros(need)
    for voice in voices:
        index = (np.arange(need) + rng.integers(len(voice))) % len(voice)
        mix += 10 ** (rng.uniform(-6, 0) / 20) * voice[index]
    return resample_poly(mix, sr // div, voice_sr // div)[:n]


def street(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Traffic rumble that swells and fades, with a two-tone horn about every two seconds (at least one)."""
    t = np.arange(n) / sr
    rumble = _shaped(n, sr, rng, lambda hz: (hz > 20) / (1 + (hz / 150) ** 1.5))
    rumble /= np.sqrt(np.mean(rumble**2)) or 1.0
    swell = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in (0.13, 0.31, 0.7))
    out = rumble * 10 ** (1.5 * swell / 20)
    for _ in range(max(1, round(n / sr / 2.0))):
        length = rng.uniform(0.15, 0.5)
        start = rng.uniform(0, max(n / sr - length, 0.0))
        base, level = rng.uniform(380, 520), rng.uniform(0.1, 0.25)
        u = np.clip(np.minimum(t - start, start + length - t) / 0.02, 0, 1)
        for ratio in (1.0, 1.26):
            for k in range(1, 6):
                if k * ratio * base < sr / 2:
                    out += level * u / k * np.sin(2 * np.pi * k * ratio * base * t)
    return out


NOISES = {"white": white, "pink": pink, "hum": hum, "babble": babble, "street": street}


def make_noise(kind: str, n: int, sr: int, seed: int = 0) -> np.ndarray:
    """`n` samples of the named noise with an RMS of 1. The same arguments give the same samples."""
    if kind not in NOISES:
        raise ValueError(f"unknown noise {kind!r}; choose from {', '.join(NOISES)}")
    if n <= 0:
        return np.zeros(0)
    x = NOISES[kind](n, sr, np.random.default_rng([seed, list(NOISES).index(kind)]))
    rms = np.sqrt(np.mean(x**2))
    return x / rms if rms > 0 else x
