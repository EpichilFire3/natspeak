"""WORLD vocoder backend: harvest, cheaptrick and d4c at 5 ms frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyworld as pw
from scipy.signal import resample_poly

from .timemap import Anchors, fit_length, semitones_at, time_map_arrays

FRAME_MS = 5.0
F0_FLOOR = 60.0
F0_CEIL = 800.0
MIN_WORLD_SR = 16_000  # below this d4c calls every frame aperiodic, so work at a multiple of the rate
SILENCE_DB = -55.0  # relative to the loudest frame; voicing found below this is an analysis error


@dataclass
class WorldState:
    sr: int
    n_samples: int
    f0: np.ndarray  # Hz per frame, 0 = unvoiced
    sp: np.ndarray
    ap: np.ndarray
    upsample: int = 1  # WORLD ran at sr * upsample

    @property
    def duration(self) -> float:
        return self.n_samples / self.sr


def _frame_rms(x: np.ndarray, sr: int, times: np.ndarray, half_s: float = 0.01) -> np.ndarray:
    power = np.concatenate([[0.0], np.cumsum(x**2)])
    lo = np.clip(((times - half_s) * sr).astype(int), 0, len(x))
    hi = np.clip(((times + half_s) * sr).astype(int), 0, len(x))
    return np.sqrt(np.maximum(power[hi] - power[lo], 0.0) / np.maximum(hi - lo, 1))


class WorldBackend:
    name = "world"

    def analyse(self, audio: np.ndarray, sr: int) -> WorldState:
        x = np.ascontiguousarray(audio, dtype=np.float64)
        if x.ndim != 1 or len(x) < int(0.05 * sr):
            raise ValueError("need mono audio of at least 50 ms")
        n_samples, up = len(x), -(-MIN_WORLD_SR // sr) if sr < MIN_WORLD_SR else 1
        source_sr = sr
        if up > 1:
            x, sr = np.ascontiguousarray(resample_poly(x, up, 1)), sr * up
        f0, times = pw.harvest(x, sr, f0_floor=F0_FLOOR, f0_ceil=F0_CEIL, frame_period=FRAME_MS)
        rms = _frame_rms(x, sr, times)
        f0[rms <= max(rms.max() * 10 ** (SILENCE_DB / 20), 1e-9)] = 0.0  # harvest can voice near-silence
        sp = pw.cheaptrick(x, f0, times, sr)
        ap = pw.d4c(x, f0, times, sr)
        return WorldState(source_sr, n_samples, f0, sp, ap, up)

    def resynthesise(self, state: WorldState, time_map: Anchors, f0_edit: Anchors) -> np.ndarray:
        src, dst = time_map_arrays(time_map, state.duration)
        step = FRAME_MS / 1000
        out_times = np.arange(int(np.ceil(dst[-1] / step)) + 1) * step
        src_times = np.interp(out_times, dst, src)

        pos = np.clip(src_times / step, 0, len(state.f0) - 1)
        a = np.floor(pos).astype(int)
        b = np.minimum(a + 1, len(state.f0) - 1)
        frac = pos - a
        # Across a voiced/unvoiced edge take the nearer frame whole: averaging would invent pitch there.
        mixed = (state.f0[a] > 0) != (state.f0[b] > 0)
        frac = np.where(mixed, np.round(frac), frac)
        w = frac[:, None]
        f0 = state.f0[a] * (1 - frac) + state.f0[b] * frac
        sp = np.exp(np.log(state.sp[a] + 1e-30) * (1 - w) + np.log(state.sp[b] + 1e-30) * w)
        ap = state.ap[a] * (1 - w) + state.ap[b] * w

        f0 = f0 * 2.0 ** (semitones_at(f0_edit, src_times) / 12)
        y = pw.synthesize(
            np.ascontiguousarray(f0),
            np.ascontiguousarray(sp),
            np.ascontiguousarray(ap),
            state.sr * state.upsample,
            FRAME_MS,
        )
        if state.upsample > 1:
            y = resample_poly(y, 1, state.upsample)
        return fit_length(y, round(dst[-1] * state.sr))
