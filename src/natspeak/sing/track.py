"""One track from start to finish: speak the lyrics, sing them, add the backing, measure the result."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from ..analysis.measures import f0_track, find_pauses
from ..audio import read_wav
from ..contracts import Melody, SyllableSpan, SynthRequest, SynthStatus, Timing
from ..quality.accuracy import onset_error_ms, pitch_error_cents
from ..quality.clicks import detect_clicks
from ..timing.aligners import ElevenLabsCharAligner, SegmenterAligner
from ..timing.aligners import _syllable_spans as syllable_spans
from ..timing.aligners import _syllables_in_words as syllables_in_words
from ..timing.segmenter import HOP_S, Features, extract_features, segment, word_units
from .backing import mix
from .render import Preset, Sung, check_preset, render
from .sargam import midi_to_hz, parse_lyrics, parse_sargam

CHANGE = 0.3  # spectral change (0..1) that counts as a new sound
STEADY_S = 0.15  # about a long spoken vowel


@dataclass
class Track:
    text: str
    melody: Melody
    sung: Sung
    mixed: np.ndarray | None
    checks: dict[str, float]


def speak(text: str, language: str, provider: str, model: str | None = None, voice: str = "default"):
    """(audio, sr, timing with syllables) through the cache; no aligner is loaded."""
    from ..cache.store import CacheStore, cached_synth
    from ..providers.registry import get_provider

    speaker = get_provider(provider)
    req = SynthRequest(
        provider=speaker.name, model=model or speaker.models[0], voice=voice, text=text, language=language)
    result = cached_synth(speaker, req, CacheStore())
    if result.status is not SynthStatus.ok or result.audio_path is None:
        raise RuntimeError(f"{speaker.name} {result.status.value}: {result.error_detail or 'no audio'}")
    timing = _syllable_timing(result.audio_path, text, language, result.provider_timing)
    return *read_wav(result.audio_path), timing


def _syllable_timing(path: Path, text: str, language: str, given: Timing | None) -> Timing:
    if given is None:
        return SegmenterAligner().align(path, text, language)
    if given.syllables:
        return given
    return ElevenLabsCharAligner(snap_to_pauses(given, *read_wav(path))).align(path, text, language)


def snap_to_pauses(timing: Timing, audio: np.ndarray, sr: int) -> Timing:
    """Move word edges to the pauses heard between them.

    ElevenLabs gives part of a pause to the letters beside it, which would be sung as a long consonant.
    """
    words = [w.model_copy() for w in timing.words]
    for a, b in find_pauses(audio, sr):
        before = max((i for i, w in enumerate(words) if w.start < a), default=None)
        if before is None or before + 1 == len(words) or words[before].end > b or words[before + 1].end <= b:
            continue  # silence inside a word is a long consonant, not a pause
        words[before].end, words[before + 1].start = a, b
    return timing.model_copy(update={"words": words})


def _shorten(feats: Features) -> tuple[Features, np.ndarray]:
    """The features with every steady stretch cut to STEADY_S, and the original time of each frame edge."""
    changes = np.flatnonzero(feats.flux[:-1] >= CHANGE)
    frames = np.arange(feats.n)
    last = np.searchsorted(changes, frames, side="right") - 1
    since = frames - np.where(last >= 0, changes[last], 0) if len(changes) else frames
    keep = np.flatnonzero(since < round(STEADY_S / HOP_S))
    edges = np.append(keep, feats.n)
    short = replace(feats, scores=feats.scores[keep], flux=feats.flux[edges], silent=feats.silent[keep],
                    rel=feats.rel[keep], duration_s=len(keep) * HOP_S)
    return short, edges * HOP_S


def find_vowels(
    audio: np.ndarray, sr: int, text: str, language: str, words: Timing | None = None
) -> list[SyllableSpan]:
    """Syllables heard in a sung take, from the audio and the text; `words` limits each to its word's span.

    The segmenter expects syllables of spoken length. A held note is far longer, so steady stretches are
    shortened before it looks and its answers are put back on the original clock. It can still start a held
    close vowel (रिश, गीत) late. A held vowel is steady, so its onset is the last spectral change up to there.
    """
    units = word_units(text, language)
    feats = extract_features(audio, sr)
    short, original = _shorten(feats)
    clock = np.arange(len(original)) * HOP_S
    if words is None:
        placed = segment(short, units)
        if placed is None:  # too short for the text
            return SegmenterAligner().align_array(audio, sr, units).syllables
        found = syllable_spans(placed, units, short.duration_s)
    else:
        spans = [w.model_copy(update={
            k: float(np.interp(getattr(w, k), original, clock)) for k in ("start", "end")})
            for w in words.words]
        found = syllables_in_words(short, units, spans)
    found = [s.model_copy(update={
        k: float(np.interp(getattr(s, k), clock, original))
        for k in ("start", "nucleus_start", "nucleus_end", "end")}) for s in found]
    peaks = find_peaks(feats.flux, height=CHANGE)[0] * HOP_S
    out, before = [], 0.0
    for s in found:
        t = s.nucleus_start
        near = peaks[(peaks > max(before, t - 0.2)) & (peaks <= t + 0.02)]
        at = min(float(near[-1]), s.nucleus_end) if len(near) else t
        out.append(s.model_copy(update={"nucleus_start": at}))
        before = t
    return out


def measure(sung: Sung, melody: Melody, text: str, language: str) -> dict[str, float]:
    """Pitch and vowel-onset error of the vocal, measured from its audio.

    pitch_*   every voiced frame between a note's start and end, against that note
    onset_*   vowels found from the audio and the text alone. On a real voice the segmenter can lose count
              of the syllables, and then the error is whole notes.
    inword_*  vowels found from the audio inside each word's sung span. A vowel that starts a word is left
              out: its place would be read back from the render, not heard. NaN when that leaves none.
              The segmenter still misplaces some held vowels by most of a note, which shows in the maximum.
    """
    audio, sr = sung.audio, sung.sr
    times, hz = f0_track(audio, sr)
    target, worst = np.zeros(len(times)), 0.0
    starts: dict[int | None, float] = {}
    for n in melody.notes:
        if n.midi is None:
            continue
        a, b = (sung.lead_s + melody.seconds(beat) for beat in (n.start_beat, n.end_beat))
        here = (times >= a) & (times < b)
        target[here] = midi_to_hz(n.midi)
        error = pitch_error_cents(times[here], hz[here], target[here])["median_cents"]
        worst = float(np.maximum(worst, error))  # keeps NaN: a note with no pitch is a failure
        starts.setdefault(n.syllable, a)
    pitch = pitch_error_cents(times, hz, target)
    goal = list(starts.values())
    onset = onset_error_ms([s.nucleus_start for s in find_vowels(audio, sr, text, language)], goal)
    guided = find_vowels(audio, sr, text, language, sung.timing)
    first = {s.word_index: s.start for s in reversed(guided)}
    heard = [(s.nucleus_start, g) for s, g in zip(guided, goal, strict=True)
             if g - first[s.word_index] > 0.005]
    inword = (onset_error_ms([a for a, _ in heard], [g for _, g in heard]) if heard
              else {"median_ms": np.nan, "max_ms": np.nan})
    return {
        "pitch_median_cents": pitch["median_cents"], "pitch_worst_note_cents": worst,
        "onset_median_ms": onset["median_ms"], "onset_max_ms": onset["max_ms"],
        "inword_median_ms": inword["median_ms"], "inword_max_ms": inword["max_ms"],
        "inword_within_30ms": float(sum(abs(a - g) <= 0.03 for a, g in heard)),
        "inword_count": float(len(heard)), "clicks": detect_clicks(audio, sr).value,
    }


def make_track(
    sargam: str, lyrics: str, language: str = "hi-IN", tempo_bpm: float = 90.0, provider: str = "synthetic",
    model: str | None = None, voice: str = "default", preset: Preset = "robot", with_backing: bool = True,
) -> Track:
    check_preset(preset)  # find mistakes before paying for speech
    lyric = parse_lyrics(lyrics, language)
    parse_sargam(sargam, lyric, language, tempo_bpm)
    audio, sr, timing = speak(lyric.text, language, provider, model, voice)
    _, hz = f0_track(audio, sr)
    if not (hz > 0).any():
        raise RuntimeError("no voiced sound found in the spoken take")
    melody = parse_sargam(sargam, lyric, language, tempo_bpm, voice_hz=float(np.median(hz[hz > 0])))
    sung = render(audio, sr, timing, melody, preset)
    checks = measure(sung, melody, lyric.text, language)
    mixed = mix(sung.audio, sr, melody, sung.lead_s) if with_backing else None
    return Track(lyric.text, melody, sung, mixed, checks)
