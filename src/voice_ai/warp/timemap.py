"""Helpers for (source_s, target_s) anchor lists shared by the warp backends."""

from __future__ import annotations

import numpy as np

Anchors = list[tuple[float, float]]


def time_map_arrays(time_map: Anchors, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Validated source and target anchors covering 0..duration.

    Audio before the first anchor and after the last keeps its original speed. The map must start at or
    after zero in both axes.
    """
    if not time_map:
        return np.array([0.0, duration]), np.array([0.0, duration])
    src, dst = (np.asarray(v, dtype=np.float64) for v in zip(*time_map, strict=True))
    if len(src) > 1 and (np.any(np.diff(src) <= 0) or np.any(np.diff(dst) <= 0)):
        raise ValueError("time_map must be strictly increasing in both source and target")
    if src[0] < 0 or dst[0] < 0 or src[-1] > duration + 1e-6:
        raise ValueError("time_map anchors must lie inside the audio")
    if src[0] > 1e-9:
        if dst[0] <= 1e-9:
            raise ValueError("time_map leaves no room for the audio before its first anchor")
        src, dst = np.insert(src, 0, 0.0), np.insert(dst, 0, 0.0)
    if src[-1] < duration - 1e-9:
        src, dst = np.append(src, duration), np.append(dst, dst[-1] + duration - src[-1])
    return src, dst


def semitones_at(f0_edit: Anchors, times: np.ndarray) -> np.ndarray:
    """Semitone offset at each source time: linear between anchors, flat outside, zero when empty."""
    if not f0_edit:
        return np.zeros(len(times))
    t, st = (np.asarray(v, dtype=np.float64) for v in zip(*f0_edit, strict=True))
    if np.any(np.diff(t) < 0):
        raise ValueError("f0_edit times must be increasing")
    return np.interp(times, t, st)


def fit_length(audio: np.ndarray, n: int) -> np.ndarray:
    """Trim or zero-pad to exactly n samples, as float32."""
    out = np.asarray(audio, dtype=np.float32)[:n]
    return np.pad(out, (0, n - len(out))) if len(out) < n else np.array(out)
