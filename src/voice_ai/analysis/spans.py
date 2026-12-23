"""How one stretch of an utterance (an amount, a phone number) was spoken: rate, pauses, level, pitch.

Measure the clean clip, before any phone-line noise: with noise less than about 20 dB below the speech,
`find_pauses` cannot see the silences, and the pauses are reported as None.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from voice_ai.contracts import Timing, WordSpan

from .measures import _frame_db, _mono, _sounding, f0_track, find_pauses

# The whole-clip measures count silences of 150 ms or more. Inside a number, the gaps between digit groups
# are shorter, so spans count from 80 ms. A long stop closure can reach that and be counted as a pause.
SPAN_MIN_PAUSE_S = 0.08
EDGE_TOLERANCE_S = 0.04  # a pause this close to a span's edge touches it: aligners are no finer
# From the loudest frame down to the quietest ones. Below this, noise hides pauses or cuts them short
# (synthetic speech in white, babble and street noise). Clean vendor clips measured 34 dB or more.
MIN_RANGE_DB = 25.0


@dataclass(frozen=True)
class SpanMeasure:
    """Times are seconds in the clip. None means the value could not be measured; `notes` says why."""

    start_s: float
    end_s: float
    duration_s: float  # end - start, inner pauses included
    n_syllables: int | None
    rate_syl_s: float | None  # syllables per second of speaking time, pauses taken out
    pause_before_s: float | None  # 0.0 when there is none, and when the span opens the text
    pause_after_s: float | None  # 0.0 when there is none, and when the span closes the text
    inner_pauses_s: tuple[float, ...]  # lengths, in order; empty, with a note, when noise hides them
    level_db_rel: float | None  # against the active level of the whole utterance
    f0_median_hz: float | None
    notes: tuple[str, ...] = ()


def active_level_dbfs(audio: np.ndarray, sr: int) -> float:
    """RMS level over the frames that carry sound, in dBFS; -inf for a silent clip."""
    x = _mono(audio)
    mask, _ = _sounding(x, sr)
    if not mask.any():
        return float("-inf")
    return _mean_db(_frame_db(x, sr)[0][mask])


def _mean_db(db: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(10 ** (db / 10))))


def _locate(
    timing: Timing, char_start: int, char_end: int
) -> tuple[float, float, int | None, list[str], list[int]]:
    """(start, end, syllable count, notes, word indexes) of the characters [char_start, char_end)."""
    if char_end <= char_start:
        raise ValueError(f"empty span: {char_start} to {char_end}")
    hit = [i for i, w in enumerate(timing.words) if w.char_start < char_end and w.char_end > char_start]
    if not hit:
        raise ValueError(f"no timed word overlaps characters {char_start} to {char_end}")
    notes: list[str] = []
    pieces: list[tuple[float, float]] = []
    count: int | None = 0
    for i in hit:
        word = timing.words[i]
        syllables = [s for s in timing.syllables if s.word_index == i]
        if not syllables:
            count = None
        if char_start > word.char_start or char_end < word.char_end:
            # Syllables carry no offsets of their own, but they can be counted off when they spell the word.
            if syllables and "".join(s.akshara for s in syllables) == word.text:
                at, inside = word.char_start, []
                for s in syllables:
                    if at < char_end and at + len(s.akshara) > char_start:
                        inside.append(s)
                    at += len(s.akshara)
                syllables = inside or syllables
                pieces.append((syllables[0].start, syllables[-1].end))
            else:
                notes.append(f"the span covers part of word {i}; the whole word was measured")
                pieces.append((word.start, word.end))
        else:
            pieces.append((word.start, word.end))
        if count is not None:
            count += len(syllables)
    if count is None:
        notes.append("the timing has no syllables for this span, so there is no syllable count or rate")
    return pieces[0][0], max(end for _, end in pieces), count, notes, hit


def _pauses_hidden(x: np.ndarray, sr: int) -> bool:
    """True when nothing in the clip is quiet enough for a pause to be told from the background."""
    if not _sounding(x, sr)[0].any():
        return False  # a silent clip has no speech to pause
    db = _frame_db(x, sr)[0]
    return bool(db.max() - np.percentile(db, 2) < MIN_RANGE_DB)


def _middle(word: WordSpan) -> float:
    return (word.start + word.end) / 2


def measure_span(audio: np.ndarray, sr: int, timing: Timing, char_start: int, char_end: int) -> SpanMeasure:
    """Measure the characters [char_start, char_end) of the text that `timing` was made from.

    Those are offsets into the text that was spoken. A `CriticalSpan` indexes the text as the application
    wrote it, so map it through the rewriting first. A word that is partly covered is measured by its covered
    syllables when they are known, and whole when they are not.
    """
    x = _mono(audio)
    start, end, count, notes, hit = _locate(timing, char_start, char_end)

    first, last = timing.words[hit[0]], timing.words[hit[-1]]
    previous = timing.words[hit[0] - 1] if hit[0] else None
    following = timing.words[hit[-1] + 1] if hit[-1] + 1 < len(timing.words) else None

    before = after = silent = 0.0
    inner = []
    hidden = _pauses_hidden(x, sr)
    pauses = [] if hidden else find_pauses(x, sr, min_s=SPAN_MIN_PAUSE_S)
    for a, b in pauses:
        silent += max(0.0, min(b, end) - max(a, start))
        # A pause that touches an edge is outside the span, even when the aligner put the edge inside it.
        if a <= start + EDGE_TOLERANCE_S:
            if b >= start - EDGE_TOLERANCE_S:
                before = b - a
        elif b >= end - EDGE_TOLERANCE_S:
            if a <= end + EDGE_TOLERANCE_S:
                after = b - a
        else:
            inner.append(b - a)
    if hidden:
        notes.append("noise is too close to the speech for pauses to be seen; the rate counts any as speech")
        before = None if previous else before
        after = None if following else after
    # A pause that misses the edge, but lies within half a word of it, shows the edge to be misplaced: it may
    # be the pause at this edge. A span that starts or ends inside a word has no such pause.
    if not before and previous and start == first.start:
        if any(b > _middle(previous) and a < _middle(first) for a, b in pauses):
            before = None
            notes.append("the span's start lies inside sound, near a pause, so the pause before is unknown")
    if not after and following and end == last.end:
        if any(b > _middle(last) and a < _middle(following) for a, b in pauses):
            after = None
            notes.append("the span's end lies inside sound, near a pause, so the pause after is unknown")
    speaking = end - start - silent
    rate = count / speaking if count and speaking > 0 else None

    mask, times = _sounding(x, sr)
    here = mask & (times >= start) & (times < end)
    level = None
    if here.any():
        level = _mean_db(_frame_db(x, sr)[0][here]) - active_level_dbfs(x, sr)
    else:
        notes.append("the span is silent, so it has no level")

    # Tracked over the whole clip, so that the tracker knows the speaker's range.
    f0_times, hz = f0_track(x, sr)
    voiced = hz[(hz > 0) & (f0_times >= start) & (f0_times < end)]
    if not voiced.size:
        notes.append("no voiced frame in the span, so it has no F0")
    return SpanMeasure(
        start_s=start, end_s=end, duration_s=end - start, n_syllables=count, rate_syl_s=rate,
        pause_before_s=before, pause_after_s=after, inner_pauses_s=tuple(inner), level_db_rel=level,
        f0_median_hz=float(np.median(voiced)) if voiced.size else None, notes=tuple(notes),
    )
