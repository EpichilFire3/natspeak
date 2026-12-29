"""Click detection: isolated spikes of energy above 4 kHz lasting about a millisecond.

Consonant bursts and voicing also have energy up there, but it carries on (a burst) or comes back
(glottal pulses) within a few milliseconds. A click does neither, so a frame is flagged only when it
stands above everything on both sides of it. Frames near a join get a lower threshold.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import maximum_filter1d, rank_filter
from scipy.signal import butter, sosfiltfilt

from ..contracts import CheckResult
from .loudness import NOT_FINITE

FRAME_S = 0.001
GUARD_FRAMES = 2  # a click smears into the frames next to it
NEAR_FRAMES = 15  # covers a glottal period down to about 67 Hz
# Clicks close together hide each other from that test, so a frame is also flagged when it stands above all
# but the loudest few frames of a wider window. Voicing and bursts fill more of it than two clicks do.
WIDE_FRAMES = 100  # each side
WIDE_SKIP = 6  # the click, its smear, and one more click
JOIN_WINDOW_S = 0.005
JOIN_DB = 6.0
GLOBAL_DB = 12.0
FLOOR_DB = -60.0  # quieter spikes are inaudible
MIN_Z = 1.5  # against the whole clip; keeps quiet wiggles out of loud passages


def find_clicks(audio: np.ndarray, sr: int, joins: Sequence[float] = ()) -> list[tuple[float, float, bool]]:
    """Flagged spikes as (time_s, height_db above the neighbours, near_a_join)."""
    x = np.asarray(audio, dtype=np.float64)
    size = max(4, round(FRAME_S * sr))
    if x.size < size * (2 * GUARD_FRAMES + 1):
        return []
    pad = NEAR_FRAMES * size
    cutoff = min(4000.0, 0.3 * sr)
    high = sosfiltfilt(butter(4, cutoff, "highpass", fs=sr, output="sos"), np.pad(x, pad))
    count = high.size // size
    energy = (high[: count * size].reshape(count, size) ** 2).mean(axis=1)
    level = 10 * np.log10(energy + 1e-12)

    span = NEAR_FRAMES - GUARD_FRAMES + 1
    shift = GUARD_FRAMES + span // 2
    side = maximum_filter1d(np.pad(level, shift, constant_values=-120.0), span)
    neighbours = np.maximum(side[: count], side[2 * shift :][:count])
    crowd = rank_filter(level, rank=-(WIDE_SKIP + 1), size=2 * WIDE_FRAMES + 1, mode="constant", cval=-120.0)
    height = level - np.maximum(np.minimum(neighbours, crowd), FLOOR_DB - JOIN_DB)

    z = (level - level.mean()) / max(level.std(), 1e-9)
    frame_s = size / sr
    times = (np.arange(count) + 0.5) * frame_s - pad / sr
    near = np.zeros(count, dtype=bool)
    for join in joins:
        near |= np.abs(times - join) <= JOIN_WINDOW_S + frame_s / 2
    local_max = level >= maximum_filter1d(level, 2 * GUARD_FRAMES + 1)
    flagged = (
        local_max & (level > FLOOR_DB) & (height > np.where(near, JOIN_DB, GLOBAL_DB)) & ((z > MIN_Z) | near)
    )
    return [(float(max(times[i], 0.0)), float(height[i]), bool(near[i])) for i in np.flatnonzero(flagged)]


def detect_clicks(audio: np.ndarray, sr: int, joins: Sequence[float] = ()) -> CheckResult:
    """Pass when no click is found. `joins` are the edit points in seconds."""
    if not np.isfinite(audio).all():
        return CheckResult(name="clicks", passed=False, detail=NOT_FINITE)
    found = find_clicks(audio, sr, joins)
    shown = ", ".join(f"{t:.3f} s{' (join)' if j else ''} +{h:.0f} dB" for t, h, j in found[:5])
    return CheckResult(
        name="clicks", passed=not found, value=float(len(found)), target="0", unit="clicks",
        detail=shown + (f" and {len(found) - 5} more" if len(found) > 5 else ""),
    )
