"""Praat PSOLA backend (Manipulation, overlap-add) through parselmouth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import parselmouth
from parselmouth.praat import call

from .timemap import Anchors, fit_length, semitones_at, time_map_arrays

TIME_STEP = 0.005
F0_FLOOR = 60.0
F0_CEIL = 800.0
EDGE = 1e-5  # gap between the two duration points that make a step
SEED = 1


@dataclass
class PsolaState:
    sr: int
    n_samples: int
    manipulation: parselmouth.Data
    times: np.ndarray  # pitch points (voiced frames only)
    f0: np.ndarray

    @property
    def duration(self) -> float:
        return self.n_samples / self.sr


class PsolaBackend:
    name = "psola"

    def analyse(self, audio: np.ndarray, sr: int) -> PsolaState:
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim != 1 or len(x) < int(0.06 * sr):
            raise ValueError("need mono audio of at least 60 ms")
        manipulation = call(parselmouth.Sound(x, sr), "To Manipulation", TIME_STEP, F0_FLOOR, F0_CEIL)
        tier = call(manipulation, "Extract pitch tier")
        n = call(tier, "Get number of points")
        times = np.array([call(tier, "Get time from index", i + 1) for i in range(n)])
        f0 = np.array([call(tier, "Get value at index", i + 1) for i in range(n)])
        return PsolaState(sr, len(x), manipulation, times, f0)

    def resynthesise(self, state: PsolaState, time_map: Anchors, f0_edit: Anchors) -> np.ndarray:
        src, dst = time_map_arrays(time_map, state.duration)
        manipulation = state.manipulation.copy()  # the replace commands edit in place

        if f0_edit and len(state.f0):
            tier = call("Create PitchTier", "edit", 0.0, state.duration)
            for t, hz in zip(
                state.times, state.f0 * 2.0 ** (semitones_at(f0_edit, state.times) / 12), strict=True
            ):
                call(tier, "Add point", float(t), float(hz))
            call([manipulation, tier], "Replace pitch tier")

        durations = call("Create DurationTier", "edit", 0.0, state.duration)
        for s0, s1, factor in zip(src, src[1:], np.diff(dst) / np.diff(src), strict=False):
            edge = min(EDGE, (s1 - s0) / 4)
            call(durations, "Add point", float(s0 + edge), float(factor))
            call(durations, "Add point", float(s1 - edge), float(factor))
        call([manipulation, durations], "Replace duration tier")

        # Praat fills unvoiced stretches from random positions, so fix the seed: same input, same audio.
        parselmouth.praat.run(f"random_initializeWithSeedUnsafelyButPredictably ({SEED})")
        try:
            out = call(manipulation, "Get resynthesis (overlap-add)")
        finally:
            parselmouth.praat.run("random_initializeSafelyAndUnpredictably ()")
        return fit_length(out.values[0], round(dst[-1] * state.sr))
