"""A one-style backing track: kick, snare, hat and bass, all made with numpy on the melody's beat grid."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from ..contracts import Melody
from ..quality.loudness import measure_lufs, normalise_loudness
from .sargam import midi_to_hz

BACKING_LU = -9.0  # against the vocal


def _shape(n: int, sr: int, decay_s: float, attack_s: float = 0.003) -> np.ndarray:
    t = np.arange(n) / sr
    tail = np.clip((n / sr - t) / 0.01, 0, 1)
    return np.clip(t / attack_s, 0, 1) * np.exp(-t / decay_s) * tail


def _kick(sr: int) -> np.ndarray:
    n = int(0.28 * sr)
    hz = 48 + 90 * np.exp(-np.arange(n) / sr / 0.03)
    return np.sin(2 * np.pi * np.cumsum(hz) / sr) * _shape(n, sr, 0.08)


def _noise(sr: int, seconds: float, band: tuple[float, float], decay_s: float, rng) -> np.ndarray:
    n = int(seconds * sr)
    hi = min(band[1], 0.45 * sr)
    sos = butter(2, (min(band[0], hi / 2), hi), "bandpass", fs=sr, output="sos")
    x = sosfilt(sos, rng.standard_normal(n))
    return x / np.abs(x).max() * _shape(n, sr, decay_s)


def _bass(sr: int, midi: float, seconds: float) -> np.ndarray:
    n = int(seconds * sr)
    phase = 2 * np.pi * float(midi_to_hz(midi)) * np.arange(n) / sr
    return sum(np.sin(k * phase) / k**2 for k in (1, 2, 3, 4)) * _shape(n, sr, 0.5, 0.008)


def backing(melody: Melody, sr: int, n_samples: int, lead_s: float = 0.0) -> np.ndarray:
    """Kick on the odd beats, snare on the even ones, hats on the halves, bass on Sa and Pa."""
    rng = np.random.default_rng(7)
    out = np.zeros(n_samples)

    def add(beat: float, sound: np.ndarray, level: float) -> None:
        at = round((lead_s + melody.seconds(beat)) * sr)
        part = sound[: max(0, n_samples - at)]
        out[at : at + len(part)] += level * part

    root = (melody.tonic_midi if melody.tonic_midi is not None else 57) % 12 + 36
    fifth = root + 7 if root < 41 else root - 5
    kick, snare = _kick(sr), _noise(sr, 0.18, (500, 6000), 0.05, rng)
    hat = _noise(sr, 0.08, (6000, 11000), 0.025, rng)
    for beat in range(int(np.ceil(melody.total_beats))):
        in_bar = beat % melody.beats_per_bar
        add(beat, snare if in_bar % 2 else kick, 0.35 if in_bar % 2 else 0.9)
        add(beat, hat, 0.12)
        add(beat + 0.5, hat, 0.08)
        if in_bar % 2 == 0:
            add(beat, _bass(sr, fifth if in_bar % 4 == 2 else root, 1.6 * 60 / melody.tempo_bpm), 0.4)
    fade = int(0.02 * sr)
    out[-fade:] *= np.linspace(1, 0, fade)
    return out


def mix(vocal: np.ndarray, sr: int, melody: Melody, lead_s: float = 0.0) -> np.ndarray:
    """The vocal with the backing under it, at the kit's target loudness."""
    under = backing(melody, sr, len(vocal), lead_s)
    under *= 10 ** ((measure_lufs(vocal, sr) + BACKING_LU - measure_lufs(under, sr)) / 20)
    return normalise_loudness(vocal + under, sr)
