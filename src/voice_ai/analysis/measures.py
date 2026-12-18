"""Acoustic measures for one clip: pauses, F0, speaking rate, level and final pitch movement.

Everything works at the clip's own sample rate; nothing here resamples.
"""

from __future__ import annotations

import math

import numpy as np

# Pauses
PAUSE_DROP_DB = 35.0  # a frame this far below the loudest frame is silent
NOISE_MARGIN_DB = 8.0  # with a noisy background, silence is this close to the noise floor
MIN_DROP_DB = 20.0  # never call anything closer than this to the maximum silent
FRAME_S = 0.010
HOP_S = 0.0025
MIN_SOUND_S = 0.015  # a blip shorter than this inside a pause (a click) does not split it

# Truncation: the last frame is this close to the clip's maximum and to the last 100 ms
CUT_DROP_DB = 25.0
CUT_DECAY_DB = 10.0

# F0
F0_FLOOR_HZ = 60.0
F0_CEILING_HZ = 600.0
F0_STEP_S = 0.005
FINAL_WINDOW_S = 0.25  # the last syllable is at most this much of the last voiced run


def _mono(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1 if x.shape[0] >= x.shape[1] else 0)
    return np.nan_to_num(x.ravel())


def _frame_db(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """RMS level in dB per frame, and the frame-centre times."""
    win = max(1, int(round(FRAME_S * sr)))
    hop = max(1, int(round(HOP_S * sr)))
    if len(x) < win:
        return np.zeros(0), np.zeros(0)
    power = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.arange(0, len(x) - win + 1, hop)
    mean = np.maximum((power[starts + win] - power[starts]) / win, 0.0)
    return 10 * np.log10(mean + 1e-12), (starts + win / 2) / sr


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index ranges where mask is True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def _sounding(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(mask, times): which frames carry sound. All False for a silent clip."""
    db, times = _frame_db(x, sr)
    if db.size == 0 or db.max() < -80.0:
        return np.zeros(db.size, dtype=bool), times
    top = db.max()
    threshold = max(top - PAUSE_DROP_DB, min(np.percentile(db, 2) + NOISE_MARGIN_DB, top - MIN_DROP_DB))
    mask = db > threshold
    for a, b in _runs(mask):
        if (b - a) * HOP_S < MIN_SOUND_S:
            mask[a:b] = False
    return mask, times


def find_pauses(audio: np.ndarray, sr: int, min_s: float = 0.15) -> list[tuple[float, float]]:
    """Silences of at least `min_s` between sounds, as (start, end) seconds.

    The threshold is relative to the loudest frame. Silence before the first sound and after the
    last one is padding, not a pause, so it is left out.
    """
    mask, times = _sounding(_mono(audio), sr)
    sounds = _runs(mask)
    pauses = []
    for (_, end), (start, _) in zip(sounds, sounds[1:], strict=False):
        # With a threshold 35 dB down, a frame counts as sounding as soon as a sliver of it overlaps
        # sound, so the sound really ends where the last sounding frame begins, and starts where the
        # first one ends.
        a = float(times[end - 1] - FRAME_S / 2)
        b = float(times[start] + FRAME_S / 2)
        if b - a >= min_s - HOP_S:
            pauses.append((a, b))
    return pauses


def ends_in_sound(audio: np.ndarray, sr: int) -> bool:
    """True when the clip stops at speaking level with no decay, as a truncated one does."""
    db, _ = _frame_db(_mono(audio), sr)
    if db.size == 0 or db.max() < -80.0:
        return False
    last = db[-1]
    return bool(last > db.max() - CUT_DROP_DB and last > db[-int(0.1 / HOP_S):].max() - CUT_DECAY_DB)


def f0_track(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(times, hz) from Praat's autocorrelation tracker; 0 marks an unvoiced frame.

    Two passes: the first finds the speaker's range, the second searches only near it, which
    removes most octave jumps.
    """
    import parselmouth

    x = _mono(audio)
    if len(x) / sr < 3.5 / F0_FLOOR_HZ or np.max(np.abs(x), initial=0.0) < 1e-5:
        return np.zeros(0), np.zeros(0)
    sound = parselmouth.Sound(x, sampling_frequency=sr)

    def track(floor: float, ceiling: float) -> tuple[np.ndarray, np.ndarray]:
        pitch = sound.to_pitch_ac(
            time_step=F0_STEP_S, pitch_floor=floor, pitch_ceiling=min(ceiling, sr / 2.1),
            octave_cost=0.02, octave_jump_cost=0.5, voiced_unvoiced_cost=0.14,
        )
        return np.asarray(pitch.xs()), np.nan_to_num(pitch.selected_array["frequency"])

    times, hz = track(F0_FLOOR_HZ, F0_CEILING_HZ)
    voiced = hz[hz > 0]
    if voiced.size < 5:
        return times, hz
    q1, q3 = np.percentile(voiced, [25, 75])
    floor, ceiling = max(F0_FLOOR_HZ, 0.65 * q1), min(F0_CEILING_HZ, 1.9 * q3)
    if len(x) / sr < 3.5 / floor or ceiling <= floor * 1.2:
        return times, hz
    return track(floor, ceiling)


def _final_movement(times: np.ndarray, hz: np.ndarray) -> tuple[float, float]:
    """(semitones per second, semitones) of a line fitted to the last voiced syllable."""
    runs = [(a, b) for a, b in _runs(hz > 0) if b - a >= 6]
    if not runs:
        return math.nan, math.nan
    a, b = runs[-1]
    keep = np.arange(a, b)
    keep = keep[times[keep] >= times[b - 1] - FINAL_WINDOW_S]
    semitones = 12 * np.log2(hz[keep])
    slope = float(np.polyfit(times[keep] - times[keep[0]], semitones, 1)[0])
    return slope, slope * float(times[keep[-1]] - times[keep[0]])


def measure_clip(audio: np.ndarray, sr: int, n_syllables: int | None = None) -> dict[str, float]:
    """Every measure for one clip. A value that cannot be measured is NaN, never 0.

    duration_s      whole file, padding included
    speech_s        first sound to last sound
    phonated_s      speech_s without the pauses
    pause_count, pause_total_s, pause_max_s     silences of 150 ms or more
    f0_median_hz, f0_range_st                   range is the 5th to 95th percentile, in semitones
    voiced_fraction                             voiced time over phonated time
    final_slope_st_s, final_rise_st             F0 movement over the last voiced syllable
    level_dbfs                                  RMS over the sounding frames
    rate_syl_s                                  syllables per phonated second; needs n_syllables
    cut_off                                     1 when the clip stops in mid-sound, else 0
    """
    x = _mono(audio)
    nan = math.nan
    out = {
        "duration_s": len(x) / sr, "speech_s": 0.0, "phonated_s": 0.0,
        "pause_count": 0.0, "pause_total_s": 0.0, "pause_max_s": 0.0,
        "f0_median_hz": nan, "f0_range_st": nan, "voiced_fraction": nan,
        "final_slope_st_s": nan, "final_rise_st": nan, "level_dbfs": nan, "rate_syl_s": nan,
        "cut_off": float(ends_in_sound(x, sr)),
    }
    mask, times = _sounding(x, sr)
    if not mask.any():
        return out
    index = np.flatnonzero(mask)
    out["speech_s"] = float(times[index[-1]] - times[index[0]] + HOP_S)
    pauses = find_pauses(x, sr)
    lengths = [b - a for a, b in pauses]
    out["pause_count"] = float(len(pauses))
    out["pause_total_s"] = float(sum(lengths))
    out["pause_max_s"] = float(max(lengths, default=0.0))
    out["phonated_s"] = max(out["speech_s"] - out["pause_total_s"], HOP_S)
    db, _ = _frame_db(x, sr)
    out["level_dbfs"] = float(10 * np.log10(np.mean(10 ** (db[mask] / 10))))
    if n_syllables:
        out["rate_syl_s"] = n_syllables / out["phonated_s"]

    f0_times, hz = f0_track(x, sr)
    voiced = hz[hz > 0]
    if voiced.size:
        low, high = np.percentile(voiced, [5, 95])
        out["f0_median_hz"] = float(np.median(voiced))
        out["f0_range_st"] = float(12 * np.log2(high / low))
        out["voiced_fraction"] = min(1.0, voiced.size * F0_STEP_S / out["phonated_s"])
        out["final_slope_st_s"], out["final_rise_st"] = _final_movement(f0_times, hz)
    return out
