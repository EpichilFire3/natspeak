"""Aligners: give every word and syllable of a text its place in the audio.

All return one WordSpan per word of the text, in order, with offsets into the original text.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from natspeak.audio import read_wav, sha256_file
from natspeak.contracts import Aligner, SyllableSpan, Timing, WordSpan
from natspeak.text.normalize import spoken_tokens
from natspeak.text.tokens import tokenize_words

from .segmenter import (
    HOP_S,
    Features,
    WordUnit,
    count_nuclei,
    expected_nuclei,
    extract_features,
    segment,
    word_units,
)

INTERPOLATED_CONFIDENCE = 0.3
MIN_SIMILARITY = 0.5
MIN_WORD_S = 0.03  # an interpolated word takes this much from its neighbours if there is no gap
AMBIGUOUS_CONFIDENCE = 0.4


def _syllable_spans(placed, words: list[WordUnit], duration: float) -> list[SyllableSpan]:
    """Join onset, nucleus and coda segments into syllables."""
    groups: dict[tuple[int, int], dict[str, tuple[float, float]]] = {}
    for seg, a, b in placed:
        span = (min(a * HOP_S, duration), min(b * HOP_S, duration))
        groups.setdefault((seg.word, seg.syllable), {})[seg.part] = span
    out = []
    for (w, j), parts in groups.items():
        spans = list(parts.values())
        out.append(
            SyllableSpan(
                akshara=words[w].syllables[j],
                word_index=w,
                start=spans[0][0],
                end=spans[-1][1],
                nucleus_start=parts["nucleus"][0],
                nucleus_end=parts["nucleus"][1],
            )
        )
    return out


def _even_syllables(unit: WordUnit, index: int, start: float, end: float) -> list[SyllableSpan]:
    edges = np.linspace(start, end, len(unit.syllables) + 1)
    return [
        SyllableSpan(
            akshara=s,
            word_index=index,
            start=a,
            end=b,
            nucleus_start=a + 0.35 * (b - a),
            nucleus_end=a + 0.85 * (b - a),
        )
        for s, a, b in zip(unit.syllables, edges[:-1].tolist(), edges[1:].tolist(), strict=True)
    ]


def _syllables_in_words(feats: Features, units: list[WordUnit], words: list[WordSpan]) -> list[SyllableSpan]:
    """Place syllables when the word times are already known."""
    out: list[SyllableSpan] = []
    for i, (unit, w) in enumerate(zip(units, words, strict=True)):
        lo, hi = round(w.start / HOP_S), min(round(w.end / HOP_S), feats.n)
        placed = None if w.interpolated else segment(feats, [unit], lo, hi, pauses=False)
        if placed is None:
            out += _even_syllables(unit, i, w.start, w.end)
            continue
        spans = [s.model_copy(update={"word_index": i}) for s in _syllable_spans(placed, [unit], w.end)]
        spans[0].start, spans[-1].end = w.start, w.end  # the word's own times are finer than the frames
        for s in (spans[0], spans[-1]):
            s.nucleus_start = min(max(s.nucleus_start, s.start), s.end)
            s.nucleus_end = min(max(s.nucleus_end, s.nucleus_start), s.end)
        out += spans
    return out


def _interpolate(
    units: list[WordUnit], times: list[tuple[float, float, float] | None], duration: float
) -> list[WordSpan]:
    """Build spans from (start, end, confidence) or None. Runs of None share the gap between their
    neighbours by syllable count. A word left without length is treated as None."""
    clock = 0.0
    times = list(times)
    for k, t in enumerate(times):
        if t is None:
            continue
        a = min(max(t[0], clock), duration)
        b = min(t[1], duration)
        times[k] = (a, b, t[2]) if b > a else None
        clock = max(clock, b)
    out: list[WordSpan] = []
    clock, i = 0.0, 0
    while i < len(units):
        j = i
        while j < len(units) and times[j] is None:
            j += 1
        if j > i:
            gap_end = duration if j == len(units) else times[j][0]
            need = MIN_WORD_S * (j - i) - (gap_end - clock)
            if need > 0:  # borrow from the neighbours, at most half of each
                before = out[-1].duration / 2 if out else 0.0
                after = (times[j][1] - times[j][0]) / 2 if j < len(units) else 0.0
                right = min(after, max(need / 2, need - before))
                left = min(before, need - right)
                clock -= left
                gap_end += right
                if out:
                    out[-1].end = clock
                if j < len(units):
                    times[j] = (gap_end, times[j][1], times[j][2])
            weights = np.cumsum([0] + [len(u.syllables) for u in units[i:j]])
            edges = clock + (gap_end - clock) * weights / weights[-1]
            for k, u in enumerate(units[i:j]):
                out.append(
                    WordSpan(
                        text=u.text,
                        char_start=u.char_start,
                        char_end=u.char_end,
                        start=float(edges[k]),
                        end=float(edges[k + 1]),
                        confidence=INTERPOLATED_CONFIDENCE,
                        interpolated=True,
                    )
                )
            clock, i = gap_end, j
            continue
        a, b, conf = times[i]
        u = units[i]
        out.append(
            WordSpan(
                text=u.text,
                char_start=u.char_start,
                char_end=u.char_end,
                start=a,
                end=b,
                confidence=min(max(conf, 0.0), 1.0),
            )
        )
        clock, i = b, i + 1
    return out


class SegmenterAligner:
    """Fully offline: energy, voicing and spectral change, with the expected syllables of each word."""

    name = "segmenter"

    def align(self, audio_path: Path, text: str, language: str) -> Timing:
        audio, sr = read_wav(audio_path)
        units = word_units(text, language)
        timing = self.align_array(audio, sr, units)
        timing.audio_sha256 = sha256_file(audio_path)
        return timing

    def align_array(self, audio: np.ndarray, sr: int, units: list[WordUnit]) -> Timing:
        if not units:
            return Timing(source=self.name, warnings=["the text has no words"])
        if not len(audio):
            raise ValueError("the audio is empty")
        feats = extract_features(audio, sr)
        placed = segment(feats, units)
        warnings = []
        if placed is None or feats.silent.all():
            words = _interpolate(units, [None] * len(units), feats.duration_s)
            syls = [
                s
                for i, (u, w) in enumerate(zip(units, words, strict=True))
                for s in _even_syllables(u, i, w.start, w.end)
            ]
            return Timing(
                words=words,
                syllables=syls,
                source=self.name,
                warnings=["audio too short or silent for this text: times are spread evenly"],
            )
        expected = expected_nuclei(units)
        found = count_nuclei(feats)
        if abs(found - expected) > max(3, 0.25 * expected):
            warnings.append(
                f"syllable count mismatch: about {expected} expected from the text, "
                f"{found} vowel peaks in the audio"
            )
        syls = _syllable_spans(placed, units, feats.duration_s)
        words = []
        for i, u in enumerate(units):
            mine = [p for p in placed if p[0].word == i]
            a, b = mine[0][1], mine[-1][2]
            fit = np.concatenate([feats.scores[x:y, seg.kind] for seg, x, y in mine]).mean()
            edge = (feats.flux[a] + feats.flux[b]) / 2
            own = [s for s in syls if s.word_index == i]
            words.append(
                WordSpan(
                    text=u.text,
                    char_start=u.char_start,
                    char_end=u.char_end,
                    start=own[0].start,
                    end=own[-1].end,
                    confidence=float(np.clip(0.5 * edge + 0.5 * np.exp(2 * fit), 0.05, 1.0)),
                )
            )
        return Timing(words=words, syllables=syls, source=self.name, warnings=warnings)


# --- Matching recognised words to the reference ---------------------------------------------------

_FOLD = {
    "\u093c": "",
    "\u0901": "\u0902",
    "\u200c": "",
    "\u200d": "",
    "ी": "ि",
    "ू": "ु",
    "ई": "इ",
    "ऊ": "उ",
    "\u2019": "",
    "'": "",
}


def fold(word: str) -> str:
    """Remove spelling differences that do not change the spoken word much."""
    w = unicodedata.normalize("NFD", word.casefold())
    for a, b in _FOLD.items():
        w = w.replace(a, b)
    return re.sub("[ङञणनम]\u094d(?=[क-भ])", "\u0902", w)  # हिन्दी = हिंदी


def similarity(a: str, b: str) -> float:
    """1 - normalised edit distance."""
    if a == b:
        return 1.0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return 1 - row[-1] / max(len(a), len(b), 1)


@dataclass
class _Piece:
    """One spoken word. A number such as 125 gives several pieces with the same owner."""

    key: str
    owner: int
    start: float = 0.0
    end: float = 0.0
    raw: str = ""  # the token as written, when it is read as a single word


def _token_pieces(token: str, spoken: str, owner: int, start: float, end: float) -> list[_Piece]:
    """The spoken words of one token, sharing its time by length."""
    keys = [fold(w) for w, _, _ in tokenize_words(spoken)]
    total, seen = sum(map(len, keys)) or 1, 0
    out = []
    for k in keys:
        a = start + (end - start) * seen / total
        seen += len(k)
        out.append(_Piece(k, owner, a, start + (end - start) * seen / total))
    if len(out) == 1:
        out[0].raw = fold(token)
    return out


def _heard_pieces(heard: list[tuple[str, float, float]], language: str) -> list[_Piece]:
    """Expand the recognised words as one text, so that 10:30 बजे reads as it does in the reference."""
    text, spans = "", []
    for word, start, end in heard:
        toks = tokenize_words(word)  # punctuation such as the dot of थीं। takes no time
        lo, hi = (toks[0][1], toks[-1][2]) if toks else (0, len(word))
        spans.append((len(text) + lo, len(text) + hi, start, end))
        text += word + " "
    out, i = [], 0
    for t in spoken_tokens(text, language):
        while t.char_start >= spans[i][1]:
            i += 1
        j = i
        while t.char_end > spans[j][1]:  # "₹" and "500" heard apart are one token
            j += 1
        (lo, hi, a0, a1), (lo2, hi2, b0, b1) = spans[i], spans[j]
        a = a0 + (a1 - a0) * (t.char_start - lo) / (hi - lo)
        b = b0 + (b1 - b0) * (t.char_end - lo2) / (hi2 - lo2)
        out += _token_pieces(text[t.char_start : t.char_end], t.text, i, a, b)
    return out


def match_pieces(ref: list[_Piece], hyp: list[_Piece]) -> list[tuple[list[int], list[int], float]]:
    """Edit-distance alignment. Returns matched (ref indices, hyp indices, similarity); one word may
    match two or three, because recognisers join and split words."""
    n, m = len(ref), len(hyp)
    cost = np.full((n + 1, m + 1), np.inf)
    move: dict[tuple[int, int], tuple[int, int, float]] = {}
    cost[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            options = []
            if i:
                options.append((cost[i - 1, j] + 1, 1, 0, 0.0))
            if j:
                options.append((cost[i, j - 1] + 1, 0, 1, 0.0))
            for di, dj in ((1, 1), (2, 1), (1, 2), (3, 1), (1, 3)):
                if i >= di and j >= dj:
                    a = "".join(p.key for p in ref[i - di : i])
                    b = "".join(p.key for p in hyp[j - dj : j])
                    s = similarity(a, b)
                    if di == dj and ref[i - 1].raw and ref[i - 1].raw == hyp[j - 1].raw:
                        s = 1.0  # the same written word, even if the context changed its reading
                    if s >= MIN_SIMILARITY and (di == dj or s >= 0.8):
                        options.append((cost[i - di, j - dj] + (1 - s) * 1.5, di, dj, s))
            if options:
                c, di, dj, s = min(options, key=lambda o: o[0])
                cost[i, j] = c
                move[i, j] = (di, dj, s)
    out = []
    i, j = n, m
    while i or j:
        di, dj, s = move[i, j]
        if di and dj:
            out.append((list(range(i - di, i)), list(range(j - dj, j)), s))
        i, j = i - di, j - dj
    return out[::-1]


def map_words(
    units: list[WordUnit], heard: list[tuple[str, float, float]], language: str, duration: float
) -> tuple[list[WordSpan], int]:
    """Give each reference word the times of the recognised words it matches. Also returns how many
    words had no match and were interpolated."""
    ref = [p for i, u in enumerate(units) for p in _token_pieces(u.text, u.spoken or u.text, i, 0.0, 0.0)]
    hyp = _heard_pieces(heard, language)
    found: list[list[tuple[float, float, float]]] = [[] for _ in units]
    for ri, hi, s in match_pieces(ref, hyp):
        a, b = hyp[hi[0]].start, hyp[hi[-1]].end
        sizes = np.cumsum([0] + [len(ref[r].key) for r in ri])
        for k, r in enumerate(ri):
            x, y = (a + (b - a) * float(sizes[q]) / float(sizes[-1] or 1) for q in (k, k + 1))
            found[ref[r].owner].append((x, y, s))
    times = [
        (min(x[0] for x in f), max(x[1] for x in f), float(np.mean([x[2] for x in f]))) if f else None
        for f in found
    ]
    words = _interpolate(units, times, duration)
    # With one of two equal neighbours missing, we cannot tell which one was heard.
    keys = [fold(u.spoken or u.text) for u in units]
    i = 0
    while i < len(words):
        j = i + 1
        while j < len(words) and keys[j] == keys[i]:
            j += 1
        if any(w.interpolated for w in words[i:j]):
            for w in words[i:j]:
                w.confidence = min(w.confidence, AMBIGUOUS_CONFIDENCE)
        i = j
    return words, sum(w.interpolated for w in words)


def usable(heard: list[tuple[str, float, float]], duration: float) -> tuple[list, list[str]]:
    """Drop words whose times are reversed, empty or outside the clip. Returns (kept, warnings)."""
    kept = [h for h in heard if 0 <= h[1] < min(h[2], duration)]
    bad = len(heard) - len(kept)
    return kept, [
        f"{bad} recognised words had times that are reversed or outside the clip: ignored"
    ] if bad else []


class SaarasSttAligner:
    """Word times from speech-to-text, mapped to the reference text.

    `stt` is any object with transcribe(audio_path, language) returning a Transcript, or a list of items
    with text, start, end.
    """

    name = "saaras"

    def __init__(self, stt: Any = None):
        self._stt = stt

    def align(self, audio_path: Path, text: str, language: str) -> Timing:
        if self._stt is None:
            from natspeak.stt import get_transcriber

            self._stt = get_transcriber("sarvam")  # cached, capped and on the ledger
        answer = self._stt.transcribe(audio_path, language)
        answer = getattr(answer, "words", answer)
        heard = [(w.text, float(w.start), float(w.end)) for w in answer]
        audio, sr = read_wav(audio_path)
        units = word_units(text, language)
        heard, warnings = usable(heard, len(audio) / sr)
        words, missing = map_words(units, heard, language, len(audio) / sr)
        if missing:
            warnings.append(
                f"{missing} of {len(units)} words had no speech-to-text match and were interpolated"
            )
        syls = _syllables_in_words(extract_features(audio, sr), units, words) if words else []
        return Timing(
            words=words,
            syllables=syls,
            source=self.name,
            audio_sha256=sha256_file(audio_path),
            warnings=warnings,
        )


class ElevenLabsCharAligner:
    """The provider's own word times, checked against the text, with syllables added from the audio."""

    name = "elevenlabs"

    def __init__(self, timing: Timing | None = None):
        self._timing = timing

    def align(self, audio_path: Path, text: str, language: str) -> Timing:
        if self._timing is None:
            raise ValueError("ElevenLabsCharAligner needs the provider_timing of the synthesis result")
        given = self._timing
        audio, sr = read_wav(audio_path)
        duration = len(audio) / sr
        units = word_units(text, language)
        warnings = list(given.warnings)
        if [w.text for w in given.words] == [u.text for u in units]:
            times = [None if w.interpolated else (w.start, w.end, w.confidence) for w in given.words]
            words = _interpolate(units, times, duration)
        else:
            heard = [(w.text, w.start, w.end) for w in given.words if not w.interpolated]
            heard, bad = usable(heard, duration)
            warnings += bad
            words, missing = map_words(units, heard, language, duration)
            warnings.append(
                f"provider words differ from the text: matched by spelling, {missing} interpolated"
            )
        syls = _syllables_in_words(extract_features(audio, sr), units, words) if words else []
        return Timing(
            words=words,
            syllables=syls,
            source=self.name,
            audio_sha256=sha256_file(audio_path),
            warnings=warnings,
        )


def _mms(**kwargs: Any) -> Aligner:
    from .neural import MmsAligner  # imported late: neural builds on this module

    return MmsAligner(**kwargs)


_ALIGNERS = {
    "segmenter": SegmenterAligner,
    "saaras": SaarasSttAligner,
    "elevenlabs": ElevenLabsCharAligner,
    "mms": _mms,
}


def get_aligner(name: str, **kwargs: Any) -> Aligner:
    """Build an aligner by name. `elevenlabs` takes timing=, `saaras` takes stt=."""
    if name not in _ALIGNERS:
        raise ValueError(f"unknown aligner {name!r}; choose from {', '.join(_ALIGNERS)}")
    return _ALIGNERS[name](**kwargs)
