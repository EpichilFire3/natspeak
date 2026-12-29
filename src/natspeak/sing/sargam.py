"""Read a line of sargam, and optionally its lyrics, into a Melody.

Tokens are separated by spaces and last one beat each. Letters: S r R g G m M P d D n N (lower case is
komal, M is tivra Ma). ' after a letter raises it an octave, , lowers it. - holds the note one more step,
. is a rest, | is a bar line. Several steps in one token share the beat equally.

Lyrics give one spoken syllable to each note in order; ~ after a syllable carries it over the next note.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..contracts import Melody, Note
from ..text.schwa import syllables
from ..text.tokens import is_number, tokenize_words

SEMITONES = {"S": 0, "r": 1, "R": 2, "g": 3, "G": 4, "m": 5, "M": 6, "P": 7, "d": 8, "D": 9, "n": 10, "N": 11}
_STEP = re.compile(r"([SrRgGmMPdDnN])([',]*)|([-.])")
DEFAULT_TONIC = 57  # A3, when neither a tonic nor a voice is given


class SargamError(ValueError):
    pass


@dataclass
class Lyric:
    text: str  # what the voice speaks: the lyrics without ~
    syllables: list[str]
    notes: list[int]  # how many notes each syllable is sung over


def hz_to_midi(hz: float) -> float:
    return 69 + 12 * float(np.log2(hz / 440))


def midi_to_hz(midi):
    return 440.0 * 2.0 ** ((np.asarray(midi, float) - 69) / 12)


def parse_lyrics(lyrics: str, language: str) -> Lyric:
    text, holds_at = "", []
    for ch in lyrics.strip():
        if ch == "~":
            holds_at.append(len(text.rstrip()))
        else:
            text += ch
    sylls, ends = [], []
    for word, start, _ in tokenize_words(text):
        if is_number(word):
            raise SargamError(f"write {word!r} in words, so that its syllables can be sung")
        for s in syllables(word, language):
            start += len(s)
            sylls.append(s)
            ends.append(start)
    if not sylls:
        raise SargamError("the lyrics have no words")
    notes = [1] * len(sylls)
    for at in holds_at:
        if at == 0:
            raise SargamError("~ must follow a syllable")
        # The syllable holding the character before the ~; punctuation belongs to the syllable before it.
        started = [i for i in range(len(ends)) if (ends[i - 1] if i else 0) < at]
        notes[started[-1]] += 1
    return Lyric(text, sylls, notes)


def _steps(line: str, beats_per_bar: int) -> list[list]:
    """[start beat, beats, semitones above the tonic or None for a rest]"""
    out: list[list] = []
    beat, bar_start = 0, 0
    for token in line.split():
        if token == "|":
            if beat > bar_start and beat - bar_start != beats_per_bar:
                raise SargamError(
                    f"the bar ending at beat {beat} has {beat - bar_start} beats, not {beats_per_bar}")
            bar_start = beat
            continue
        found = list(_STEP.finditer(token))
        if "".join(m[0] for m in found) != token:
            raise SargamError(f"cannot read {token!r}; use S r R g G m M P d D n N with ' or , and - . |")
        for i, m in enumerate(found):
            start, length = beat + i / len(found), 1 / len(found)
            if m[3] == "-":
                if not out:
                    raise SargamError("- has no note before it to hold")
                out[-1][1] += length
            elif m[3] == ".":
                out.append([start, length, None])
            else:
                octave = m[2].count("'") - m[2].count(",")
                out.append([start, length, SEMITONES[m[1]] + 12 * octave])
        beat += 1
    if not any(s[2] is not None for s in out):
        raise SargamError("the line has no notes")
    return out


def fit_tonic(offsets: Sequence[float], beats: Sequence[float], voice_hz: float) -> int:
    """The semitone for Sa that puts the melody's median pitch, weighted by length, nearest the voice's."""
    order = np.argsort(offsets)
    cum = np.cumsum(np.asarray(beats)[order])
    middle = np.asarray(offsets)[order][np.searchsorted(cum, cum[-1] / 2)]
    return round(hz_to_midi(voice_hz) - middle)


def parse_sargam(
    line: str, lyrics: str | Lyric | None = None, language: str = "hi-IN", tempo_bpm: float = 90.0,
    beats_per_bar: int = 4, swing: float = 0.5, voice_hz: float | None = None, tonic_midi: int | None = None,
) -> Melody:
    """`tonic_midi` fixes Sa; otherwise it is chosen to suit `voice_hz`, the voice's median pitch."""
    steps = _steps(line, beats_per_bar)
    sung = [s for s in steps if s[2] is not None]
    if tonic_midi is None:
        _, beats, offsets = zip(*sung, strict=True)
        tonic_midi = DEFAULT_TONIC if voice_hz is None else fit_tonic(offsets, beats, voice_hz)
    owners: list[int | None] = [None] * len(sung)
    if lyrics is not None:
        lyric = parse_lyrics(lyrics, language) if isinstance(lyrics, str) else lyrics
        owners = [i for i, n in enumerate(lyric.notes) for _ in range(n)]
        if len(owners) != len(sung):
            held = len(owners) - len(lyric.syllables)
            raise SargamError(
                f"the lyrics have {len(lyric.syllables)} syllables"
                + (f" and {held} ~ ({len(owners)} notes needed)" if held else "")
                + f" but the melody has {len(sung)} notes; syllables: {' '.join(lyric.syllables)}")
    notes, k = [], 0
    for start, beats, offset in steps:
        if offset is None:
            notes.append(Note(start_beat=start, beats=beats))
            continue
        if notes and notes[-1].midi is None and k and owners[k] is not None and owners[k] == owners[k - 1]:
            raise SargamError(f"~ cannot carry a syllable over the rest before beat {start:g}")
        notes.append(Note(start_beat=start, beats=beats, midi=tonic_midi + offset, syllable=owners[k]))
        k += 1
    return Melody(
        tempo_bpm=tempo_bpm, beats_per_bar=beats_per_bar, tonic_midi=tonic_midi, swing=swing, notes=notes)
