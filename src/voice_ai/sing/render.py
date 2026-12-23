"""Sing a spoken take: vowel onsets on the beat, pitch written from the notes, one WORLD synthesis.

Consonants keep their natural length and sit just before the beat. Only the middle of each vowel stretches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import pyworld as pw
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly

from ..contracts import Melody, SyllableSpan, Timing
from ..quality.loudness import normalise_loudness
from ..warp.timemap import fit_length
from ..warp.world_backend import FRAME_MS, WorldBackend, WorldState
from .sargam import midi_to_hz

Preset = Literal["robot", "smooth"]

LEAD_S = 0.3  # before beat 0, room for the first consonant
TAIL_S = 0.2
EDGE_S = 0.03  # this much of a vowel at each end keeps its natural length
MIN_VOWEL = 0.5  # share of a note the vowel keeps when the consonants around it are long
FADE_IN_S, FADE_OUT_S = 0.01, 0.05
GLIDE_S = 0.06
VIBRATO_HZ, VIBRATO_CENTS, VIBRATO_AFTER_S = 5.5, 20.0, 0.25
MAX_APERIODICITY = 0.5  # stretched breath noise sounds like mush


@dataclass
class Sung:
    audio: np.ndarray
    sr: int
    timing: Timing
    pitch_times: np.ndarray  # s
    pitch_hz: np.ndarray  # the pitch asked for; 0 in rests
    lead_s: float  # where beat 0 falls


@dataclass
class _Syllable:
    source: SyllableSpan
    notes: list[tuple[float, float, float, float]]  # start s, end s, midi, velocity
    onset: float = 0.0  # lengths of the consonants in the output
    coda: float = 0.0
    end: float = 0.0  # end of the coda in the output

    @property
    def vowel_start(self) -> float:
        return self.notes[0][0]

    @property
    def start(self) -> float:
        return self.vowel_start - self.onset

    @property
    def vowel_end(self) -> float:
        return self.end - self.coda


def _plan(timing: Timing, melody: Melody, lead_s: float) -> list[_Syllable]:
    groups: dict[int, list] = {}
    for n in melody.notes:
        if n.midi is None:
            continue
        if n.syllable is None:
            raise ValueError("every note needs a syllable; give the melody its lyrics")
        start, end = (lead_s + melody.seconds(beat) for beat in (n.start_beat, n.end_beat))
        groups.setdefault(n.syllable, []).append((start, end, n.midi, n.velocity))
    if list(groups) != list(range(len(timing.syllables))):
        raise ValueError(
            f"the melody sings {len(groups)} syllables but the audio has {len(timing.syllables)}")
    plan = [_Syllable(s, groups[i]) for i, s in enumerate(timing.syllables)]
    for s in plan:
        s.onset = max(0.0, s.source.nucleus_start - s.source.start)
        s.coda = max(0.0, s.source.end - s.source.nucleus_end)
        s.end = s.notes[-1][1]
    plan[0].onset = min(plan[0].onset, lead_s)
    for s, nxt in zip(plan, plan[1:] + [None], strict=True):
        joined = nxt is not None and nxt.vowel_start - s.end < 1e-6
        if nxt is not None and not joined:
            nxt.onset = min(nxt.onset, nxt.vowel_start - s.end)
        cluster = s.coda + (nxt.onset if joined else 0.0)
        room = (1 - MIN_VOWEL) * (s.end - s.vowel_start)
        if cluster > room:
            s.coda *= room / cluster
            if joined:
                nxt.onset *= room / cluster
        if joined:
            s.end = nxt.start
    return plan


def _time_map(plan: list[_Syllable]) -> tuple[np.ndarray, np.ndarray]:
    """Output and source times. A pause in the speech is stepped over unless the melody rests there."""
    pairs = []
    for s in plan:
        a, b = s.source.nucleus_start, max(s.source.nucleus_end, s.source.nucleus_start + 0.01)
        edge = min(EDGE_S, (b - a) / 3, (s.vowel_end - s.vowel_start) / 3)
        pairs += [
            (s.start, s.source.start), (s.vowel_start, a), (s.vowel_start + edge, a + edge),
            (s.vowel_end - edge, b - edge), (s.vowel_end, b), (s.end, max(b, s.source.end)),
        ]
    dst, src = np.array(pairs).T
    return dst, src


def _pitch(plan: list[_Syllable], times: np.ndarray, preset: Preset) -> np.ndarray:
    """Hz at each time. A note starts with its syllable's consonant, so the vowel is on pitch at once."""
    midi = np.full(len(times), np.nan)
    before = None
    for s in plan:
        for j, (start, end, note, _) in enumerate(s.notes):
            lo, hi = (s.start if j == 0 else start), (s.end if j + 1 == len(s.notes) else end)
            here = (times >= lo - 1e-9) & (times < hi)
            t = times[here]
            value = np.full(len(t), float(note))
            if preset == "smooth":
                if before is not None and lo - before[1] < 1e-6:
                    x = np.clip((t - lo) / GLIDE_S, 0, 1)
                    value += (before[0] - note) * (0.5 + 0.5 * np.cos(np.pi * x))
                depth = np.clip((t - start - VIBRATO_AFTER_S) / 0.2, 0, 1) * VIBRATO_CENTS / 100
                value += depth * np.sin(2 * np.pi * VIBRATO_HZ * (t - start - VIBRATO_AFTER_S))
            midi[here] = value
            before = (note, hi)
    return np.where(np.isnan(midi), 0.0, midi_to_hz(np.nan_to_num(midi)))


def _gain(plan: list[_Syllable], n: int, sr: int) -> np.ndarray:
    """Fades at every rest and at both ends, and each note's velocity."""
    t = np.arange(n) / sr
    level = np.zeros(n)
    for s in plan:
        for j, (start, end, _, velocity) in enumerate(s.notes):
            lo, hi = (s.start if j == 0 else start), (s.end if j + 1 == len(s.notes) else end)
            level[(t >= lo) & (t < hi)] = velocity
    level = uniform_filter1d(level, max(3, int(0.01 * sr)))
    runs: list[list[float]] = []
    for s in plan:
        if runs and s.start - runs[-1][1] < 1e-6:
            runs[-1][1] = s.end
        else:
            runs.append([s.start, s.end])
    fade = np.zeros(n)
    for a, b in runs:
        x = np.minimum(np.clip((t - a) / FADE_IN_S, 0, 1), np.clip((b - t) / FADE_OUT_S, 0, 1))
        fade = np.maximum(fade, 0.5 - 0.5 * np.cos(np.pi * x))
    return level * fade


def _synthesise(state: WorldState, src: np.ndarray, vowel: np.ndarray, hz: np.ndarray) -> np.ndarray:
    pos = np.clip(src / (FRAME_MS / 1000), 0, len(state.f0) - 1)
    voiced = np.flatnonzero(state.f0 > 0)
    if not len(voiced):
        raise ValueError("no voiced sound found in the audio")
    # Vowels are voiced throughout: a frame the tracker missed is replaced by the nearest voiced one.
    after = np.clip(np.searchsorted(voiced, pos), 0, len(voiced) - 1)
    before = np.maximum(after - 1, 0)
    near = np.where(pos - voiced[before] < voiced[after] - pos, voiced[before], voiced[after])
    a = np.floor(pos).astype(int)
    b = np.minimum(a + 1, len(state.f0) - 1)
    missed = vowel & ((state.f0[a] == 0) | (state.f0[b] == 0))
    a, b = np.where(missed, near, a), np.where(missed, near, b)
    w = (pos - np.floor(pos))[:, None]
    sp = np.exp(np.log(state.sp[a] + 1e-30) * (1 - w) + np.log(state.sp[b] + 1e-30) * w)
    ap = state.ap[a] * (1 - w) + state.ap[b] * w
    ap = np.where(vowel[:, None], np.minimum(ap, MAX_APERIODICITY), ap)
    nearest = np.where(w[:, 0] < 0.5, a, b)
    f0 = np.where(vowel | (state.f0[nearest] > 0), hz, 0.0)
    y = pw.synthesize(*map(np.ascontiguousarray, (f0, sp, ap)), state.sr * state.upsample, FRAME_MS)
    return resample_poly(y, 1, state.upsample) if state.upsample > 1 else y


def _new_timing(timing: Timing, plan: list[_Syllable]) -> Timing:
    sylls = [
        s.source.model_copy(update={
            "start": s.start, "nucleus_start": s.vowel_start, "nucleus_end": s.vowel_end, "end": s.end})
        for s in plan
    ]
    words = []
    for i, w in enumerate(timing.words):
        own = [s for s in sylls if s.word_index == i]
        words.append(w.model_copy(update={"start": own[0].start, "end": own[-1].end}) if own else w)
    return Timing(words=words, syllables=sylls, source=f"sung:{timing.source}", warnings=timing.warnings)


def check_preset(preset: str) -> None:
    if preset not in get_args(Preset):
        raise ValueError(f"unknown preset {preset!r}; use {' or '.join(get_args(Preset))}")


def render(
    audio: np.ndarray, sr: int, timing: Timing, melody: Melody, preset: Preset = "robot",
    lead_s: float = LEAD_S,
) -> Sung:
    """Sing `audio`. Beat 0 of the melody falls at `lead_s` in the result."""
    check_preset(preset)
    if not timing.syllables:
        raise ValueError("the timing has no syllables")
    plan = _plan(timing, melody, lead_s)
    n = round((lead_s + melody.seconds(melody.total_beats) + TAIL_S) * sr)
    times = np.arange(int(np.ceil(n / sr / (FRAME_MS / 1000))) + 1) * FRAME_MS / 1000
    vowel = np.zeros(len(times), dtype=bool)
    for s in plan:
        vowel |= (times >= s.vowel_start) & (times <= s.vowel_end)
    hz = _pitch(plan, times, preset)
    vowel &= hz > 0
    y = _synthesise(WorldBackend().analyse(audio, sr), np.interp(times, *_time_map(plan)), vowel, hz)
    y = fit_length(y, n) * _gain(plan, n, sr)
    return Sung(normalise_loudness(y, sr), sr, _new_timing(timing, plan), times, hz, lead_s)
