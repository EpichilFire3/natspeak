"""Apply parsed markup to synthesised audio.

All tags become one time map and one F0 curve, so the audio is resynthesised once. Pauses, the emphasis
gain and loudness are applied to the result.

A pause value is the total silence at that point, as `find_pauses` measures it: silence the source already
has there is topped up, or shortened if it is longer. Explicit pauses at one point add up, and replace a
phrase break's default pause. At the very start or end of the clip the silence is simply added.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfiltfilt

from voice_ai.analysis.measures import _runs, find_pauses
from voice_ai.contracts import MarkupDoc, Tag, TagKind, Timing, WarpBackend, WordSpan
from voice_ai.quality.loudness import normalise_loudness

from .timemap import time_map_arrays

MIN_SPAN_S = 0.010  # a tag over less audio than this does nothing
OVERRUN_S = 0.050  # a timing may run this far past the audio before it counts as the wrong one
CUT_SEARCH_S = 0.035  # how far from the timed boundary the signal is searched
CUT_DIP_DB = 10.0
# Opening a pause in continuous sound drops twice this much, from the quiet side of the cut: neighbouring
# sounds overlap there. A `//` syllable gets the same time back in the stretch.
CUT_TRIM_S = 0.005
# Consonant noise starting or stopping: the level above the cutoff changes this much between two windows.
EDGE_HZ = 4000.0
EDGE_DB = 12.0
EDGE_WINDOW_S = 0.008
# Levels below these count as quiet. A start can be faint; a noise dying away has stopped well before -65.
ONSET_FLOOR_DB = -65.0
OFFSET_FLOOR_DB = -55.0
EDGE_MARGIN_S = 0.002  # stay this far on the quiet side of an edge


@dataclass
class WarpConfig:
    emphasis_st: float = 2.0
    emphasis_stretch: float = 1.15
    emphasis_db: float = 2.0
    phrase_stretch: float = 1.3
    phrase_pause_ms: float = 250.0
    f0_ramp_s: float = 0.030
    gain_ramp_s: float = 0.020
    fade_s: float = 0.010
    max_semitones: float = 4.0  # beyond these, warn
    min_stretch: float = 0.7
    max_stretch: float = 1.4
    target_lufs: float | None = -16.0  # None leaves the level alone
    peak_dbfs: float = -1.0


@dataclass
class WarpResult:
    audio: np.ndarray
    sr: int
    timing: Timing
    joins: list[float] = field(default_factory=list)  # output seconds
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Cut:
    """Silence edit at one word gap, in resynthesised time: drop audio from a to b, insert `silence`."""

    gap: int  # number of words before it
    a: float
    b: float
    silence: float
    start: float = 0.0  # where the source silence begins
    inside: dict[int, float] = field(default_factory=dict)  # unheard words in it: seconds after `start`


class _Plan:
    """Turns tags into stretches, F0 curves, pauses and gains on the source timeline."""

    def __init__(
        self,
        timing: Timing,
        doc: MarkupDoc,
        config: WarpConfig,
        duration: float,
        silences: list[tuple[float, float]],
    ):
        self.timing, self.doc, self.config, self.duration = timing, doc, config, duration
        self.silences = silences  # in the source audio
        self.extra: list[tuple[float, float, float]] = []  # seconds added to a span, to make up for a cut
        self.warnings: list[str] = []
        self.stretches: list[tuple[float, float, float]] = []
        self.curves: list[list[tuple[float, float]]] = []
        self.emphasised: set[int] = set()
        self.pauses: dict[int, float] = defaultdict(float)  # gap -> seconds, explicit pauses
        self.phrases: set[int] = set()
        for w in timing.words:
            if doc.plain_text[w.char_start : w.char_end] != w.text:
                self.warnings.append(
                    f"timing word {w.text!r} does not match the plain text at {w.char_start}"
                )
                break
        for tag in doc.tags:
            self._add(tag)

    def _add(self, tag: Tag) -> None:
        c = self.config
        if tag.kind is TagKind.pause:
            self.pauses[self._gap(tag)] += (tag.value or 0.0) / 1000
        elif tag.kind is TagKind.phrase:
            gap = self._gap(tag)
            if gap and gap not in self.phrases:
                a, b = self._last_syllable(gap - 1)
                if self._stretch(tag, a, b, c.phrase_stretch) and self._will_trim(gap):
                    self.extra.append((a, b, 2 * CUT_TRIM_S))
            self.phrases.add(gap)
        elif tag.kind is TagKind.emphasis:
            for i in self._words(tag):
                if i in self.emphasised:
                    continue
                w = self.timing.words[i]
                if not self._stretch(tag, w.start, w.end, c.emphasis_stretch):
                    continue
                self.emphasised.add(i)
                a, b = self._nucleus(i)
                mid, half = (a + b) / 2, 0.3 * (b - a)
                self.curves.append(
                    [(w.start, 0.0), (mid - half, c.emphasis_st), (mid + half, c.emphasis_st), (w.end, 0.0)]
                )
        else:
            span = self._span(tag)
            if span is None:
                return
            a, b = span
            if tag.kind is TagKind.rate:
                self._stretch(tag, a, b, 1.0 / (tag.value or 1.0))
            else:
                st, ramp = tag.value or 0.0, min(c.f0_ramp_s, (b - a) / 3)
                self.curves.append([(a, 0.0), (a + ramp, st), (b - ramp, st), (b, 0.0)])

    def _long_enough(self, tag: Tag, a: float, b: float) -> bool:
        if b - a >= MIN_SPAN_S:
            return True
        self.warnings.append(
            f"{tag.kind} tag at character {tag.char_start} covers under 10 ms of audio; ignored"
        )
        return False

    def _stretch(self, tag: Tag, a: float, b: float, factor: float) -> bool:
        ok = self._long_enough(tag, a, b)
        if ok:
            self.stretches.append((a, b, factor))
        return ok

    def _will_trim(self, gap: int) -> bool:
        """Whether the pause at `gap` will be opened in continuous sound, which drops some of it."""
        words = self.timing.words
        if gap >= len(words):
            return False
        lo, hi = words[gap - 1].end - 0.03, words[gap].start + 0.03
        return not any(min(b, hi) > max(a, lo) for a, b in self.silences)

    def _words(self, tag: Tag) -> list[int]:
        hit = [
            i for i, w in enumerate(self.timing.words)
            if w.char_start < tag.char_end and w.char_end > tag.char_start
        ]  # fmt: skip
        if not hit:
            self.warnings.append(
                f"{tag.kind} tag at character {tag.char_start} covers no timed word; ignored"
            )
        return hit

    def _span(self, tag: Tag) -> tuple[float, float] | None:
        hit = self._words(tag)
        if not hit:
            return None
        a = self._char_time(hit[0], tag.char_start)
        b = self._char_time(hit[-1], tag.char_end)
        return (a, b) if self._long_enough(tag, a, b) else None

    def _char_time(self, index: int, char: int) -> float:
        """Time of a character edge: the word's edge, or the nearest syllable edge inside the word."""
        w = self.timing.words[index]
        if char <= w.char_start:
            return w.start
        if char >= w.char_end:
            return w.end
        target = (char - w.char_start) / (w.char_end - w.char_start)
        syls = [s for s in self.timing.syllables if s.word_index == index]
        total = sum(len(s.akshara) for s in syls)
        if not total:
            return w.start + target * w.duration
        edges, seen = [(0.0, w.start)], 0
        for s in syls:
            seen += len(s.akshara)
            edges.append((seen / total, s.end))
        return min(edges, key=lambda e: abs(e[0] - target))[1]

    def _gap(self, tag: Tag) -> int:
        at = tag.char_start
        for i, w in enumerate(self.timing.words):
            if w.char_start < at < w.char_end:
                gap = i if at - w.char_start < w.char_end - at else i + 1
                side = "before" if gap == i else "after"
                self.warnings.append(
                    f"{tag.kind} at character {at} is inside {w.text!r}; moved {side} the word"
                )
                return gap
        return sum(w.char_end <= at for w in self.timing.words)

    def _last_syllable(self, word: int) -> tuple[float, float]:
        syls = [s for s in self.timing.syllables if s.word_index == word and s.duration > 0]
        if syls:
            return syls[-1].start, syls[-1].end
        w = self.timing.words[word]
        self.warnings.append(f"no syllables for {w.text!r}; lengthened the end of the word")
        return w.end - min(0.2, w.duration / 2), w.end

    def _nucleus(self, word: int) -> tuple[float, float]:
        """The word's longest vowel, the first one on a tie."""
        syls = [s for s in self.timing.syllables if s.word_index == word and s.nucleus_end > s.nucleus_start]
        if syls:
            best = max(syls, key=lambda s: round(s.nucleus_end - s.nucleus_start, 3))
            return best.nucleus_start, best.nucleus_end
        w = self.timing.words[word]
        return w.start + w.duration * 0.35, w.start + w.duration * 0.65

    def pause_requests(self) -> dict[int, float]:
        default = self.config.phrase_pause_ms / 1000
        return {g: self.pauses.get(g) or default for g in sorted({*self.pauses, *self.phrases})}

    def time_map(self) -> list[tuple[float, float]]:
        spans = [(max(a, 0.0), min(b, self.duration), f) for a, b, f in self.stretches if f != 1.0]
        if not spans:
            return []
        edges = [0.0]
        for t in sorted({self.duration, *(t for a, b, _ in spans for t in (a, b))}):
            if t - edges[-1] > 1e-4:
                edges.append(t)
        edges[-1] = self.duration
        out, now, worst = [(0.0, 0.0)], 0.0, 1.0
        for a, b in zip(edges, edges[1:], strict=False):
            mid = (a + b) / 2
            factor = float(np.prod([f for s, e, f in spans if s <= mid < e]))
            worst = max(worst, factor, key=lambda f: abs(np.log(f)))
            now += (b - a) * factor
            now += sum(x * max(0.0, min(b, e) - max(a, s)) / (e - s) for s, e, x in self.extra)
            out.append((b, now))
        if not self.config.min_stretch - 1e-9 <= worst <= self.config.max_stretch + 1e-9:
            self.warnings.append(
                f"combined stretch of {worst:.2f}x is outside "
                f"{self.config.min_stretch:g}-{self.config.max_stretch:g}x; expect artefacts"
            )
        return out

    def f0_edit(self) -> list[tuple[float, float]]:
        curves = [np.asarray(c) for c in self.curves if any(st for _, st in c)]
        if not curves:
            return []
        times = np.unique(np.concatenate([[0.0, self.duration], *(c[:, 0] for c in curves)]))
        total = sum(np.interp(times, c[:, 0], c[:, 1], left=0.0, right=0.0) for c in curves)
        worst = float(total[np.argmax(np.abs(total))])
        if abs(worst) > self.config.max_semitones + 1e-9:
            self.warnings.append(
                f"combined pitch shift of {worst:+.1f} st is beyond ±{self.config.max_semitones:g} st; "
                "expect artefacts"
            )
        return list(zip(times.tolist(), total.tolist(), strict=True))


def _noise_edges(audio: np.ndarray, sr: int, start: float, stop: float) -> list[tuple[float, bool]]:
    """Where high-frequency noise starts (True) or stops (False) between `start` and `stop`."""
    pad, win = int(0.02 * sr), max(1, int(EDGE_WINDOW_S * sr))
    first = max(0, int(start * sr) - win - pad)
    part = audio[first : int(stop * sr) + win + pad].astype(np.float64)
    if len(part) <= 2 * win + 32:
        return []
    high = sosfiltfilt(butter(4, min(EDGE_HZ, 0.3 * sr), "highpass", fs=sr, output="sos"), part)
    total = np.concatenate([[0.0], np.cumsum(high**2)])
    level = 10 * np.log10((total[win:] - total[:-win]) / win + 1e-12)
    edges = []
    for sign, floor in ((1, ONSET_FLOOR_DB), (-1, OFFSET_FLOOR_DB)):
        floored = np.maximum(level, floor)
        step = sign * (floored[win:] - floored[:-win])  # step[i] is at sample first + win + i
        for a, b in _runs(step >= EDGE_DB):
            at = (first + win + a + int(np.argmax(step[a:b]))) / sr
            if start <= at <= stop:
                edges.append((at, sign > 0))
    return edges


def _cut_region(audio: np.ndarray, sr: int, lo: float, hi: float) -> tuple[float, float]:
    """The audio to drop when a pause is opened between a word ending at `lo` and the next starting at `hi`.

    The timing only says roughly where that is, so the signal around it decides: a clear dip in level first,
    else the quiet side of the nearest start of consonant noise, else the nearest end of it, else the
    middle of the gap. Cutting just inside a noise would leave a sliver of it beside the pause: a tick.
    """
    duration, trim = len(audio) / sr, 2 * CUT_TRIM_S
    middle = min(max((lo + hi) / 2, 0.0), duration)
    start, stop = max(0.0, min(lo, hi) - CUT_SEARCH_S), min(duration, max(lo, hi) + CUT_SEARCH_S)

    win = max(1, int(0.01 * sr))
    a = max(0, int(start * sr) - win // 2)
    b = min(len(audio), int(stop * sr) + win // 2)
    if b - a > win:
        power = np.convolve(audio[a:b].astype(np.float64) ** 2, np.ones(win), "valid")
        best = int(np.argmin(power))
        # A dip has louder sound on both sides; the edge between a soft consonant and a vowel does not count.
        rim = min(power[: best + 1].max(), power[best:].max())
        if power[best] <= rim * 10 ** (-CUT_DIP_DB / 10):
            at = (a + best + win / 2) / sr
            return max(0.0, at - CUT_TRIM_S), min(duration, at + CUT_TRIM_S)

    edges = _noise_edges(audio, sr, start, stop)
    for rising in (True, False):
        near = [t for t, up in edges if up is rising]
        if near:
            at = min(near, key=lambda t: abs(t - middle))
            at += -EDGE_MARGIN_S if rising else EDGE_MARGIN_S
            return max(0.0, at - trim), min(duration, at)  # an end of noise gives up its tail, not what follows

    # No landmark: drop whichever side of the middle is quieter.
    def energy(a: float) -> float:
        return float(np.sum(audio[max(0, int(a * sr)) : int((a + trim) * sr)].astype(np.float64) ** 2))

    a = max(0.0, min((middle - trim, middle), key=energy))
    return a, min(duration, a + trim)


def _plan_cuts(audio, sr, words: list[WordSpan], requests: dict[int, float]) -> list[_Cut]:
    """Sorted cuts that never overlap. Requests that fall in one source silence share one cut."""
    if not requests:
        return []
    duration, silences = len(audio) / sr, find_pauses(audio, sr, min_s=0.02)
    groups: list[tuple[int | None, list[int]]] = []  # (silence index, gaps)
    for gap in sorted(requests):
        match = None
        if 0 < gap < len(words):
            lo, hi = words[gap - 1].end, words[gap].start
            near = [(min(b, hi + 0.03) - max(a, lo - 0.03), k) for k, (a, b) in enumerate(silences)]
            overlap, k = max(near, default=(0.0, 0))
            match = k if overlap > 0 else None
        last = groups[-1][0] if groups else None
        if match is not None and last is not None and match <= last:
            groups[-1][1].append(gap)
        else:
            groups.append((match, [gap]))

    cuts, done = [], 0.0  # everything before `done` is already settled
    for k, gaps in groups:
        want = sum(requests[g] for g in gaps)
        if k is None:
            gap = gaps[0]
            if gap in (0, len(words)):
                at = 0.0 if gap == 0 else duration
                cuts.append(_Cut(gap, at, at, want, at))
            else:
                a, b = (max(done, t) for t in _cut_region(audio, sr, words[gap - 1].end, words[gap].start))
                cuts.append(_Cut(gap, a, b, want, a))
                at = b
            done = at
            continue
        a, b = max(silences[k][0], done), max(silences[k][1], done)
        if want >= b - a:
            mid = (a + b) / 2
            cut = _Cut(gaps[0], mid, mid, want - (b - a), a)
        else:
            cut = _Cut(gaps[0], a + want / 2, b - want / 2, 0.0, a)
        for word in range(gaps[0], gaps[-1]):
            cut.inside[word] = sum(requests[g] for g in gaps if g <= word)
        cuts.append(cut)
        done = b
    return cuts


def _insert_silence(audio, sr, cuts: list[_Cut], fade_s: float) -> tuple[np.ndarray, list[float]]:
    """Carry out the cuts with a short fade on each side. Returns the audio and the join times."""
    pieces, joins, pos, length = [], [], 0, 0
    fade_next = False
    n_fade = max(1, int(fade_s * sr))
    for cut in [*cuts, None]:
        stop = len(audio) if cut is None else min(round(cut.a * sr), len(audio))
        piece = np.array(audio[pos:stop], dtype=np.float32)
        n = min(n_fade, len(piece) // 2)
        ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(n) / max(n, 1))).astype(np.float32)
        if n and fade_next:
            piece[:n] *= ramp
        if n and cut is not None:
            piece[-n:] *= ramp[::-1]
        pieces.append(piece)
        length += len(piece)
        if cut is None:
            break
        n_silence = round(cut.silence * sr)
        pieces.append(np.zeros(n_silence, dtype=np.float32))
        joins += sorted({length / sr, (length + n_silence) / sr})
        length += n_silence
        pos, fade_next = min(round(cut.b * sr), len(audio)), True
    return np.concatenate(pieces), [t for t in joins if 0 < t < length / sr]


def _shifted(timing: Timing, cuts: list[_Cut], duration: float) -> Timing:
    """Move a timing through the cuts. Words before a pause end by it; words after start after it."""

    def move(t: float, gap: int | None) -> float:
        shift, floor, ceiling = 0.0, 0.0, duration
        for cut in cuts:
            if gap in cut.inside:
                return min(cut.start + shift + cut.inside[gap], duration)
            after = t >= cut.b if gap is None else cut.gap <= gap
            if after:
                floor = cut.a + shift + cut.silence
                shift += cut.silence - (cut.b - cut.a)
            else:
                ceiling = cut.a + shift
                break
        return float(np.clip(t + shift, floor, max(ceiling, floor)))

    return _map_timing(timing, move)


def _map_timing(timing: Timing, move) -> Timing:
    def span(item, gap, *names):
        return item.model_copy(update={n: move(getattr(item, n), gap) for n in ("start", "end", *names)})

    out = timing.model_copy(
        update={
            "words": [span(w, i) for i, w in enumerate(timing.words)],
            "syllables": [span(s, s.word_index, "nucleus_start", "nucleus_end") for s in timing.syllables],
            "phonemes": [span(p, p.word_index) for p in timing.phonemes],
            "audio_sha256": None,  # this is no longer the source audio
        }
    )
    return Timing.model_validate(out.model_dump())  # model_copy skips the validators


def _fit_timing(timing: Timing, duration: float) -> Timing:
    """Trim a timing to the audio. One that runs well past the end belongs to some other audio."""
    end = max((s.end for s in [*timing.words, *timing.syllables, *timing.phonemes]), default=0.0)
    if end > duration + OVERRUN_S:
        raise ValueError(
            f"timing ends at {end:.3f} s but the audio is {duration:.3f} s long; is it for this clip?"
        )
    return _map_timing(timing, lambda t, _: min(t, duration))


def _lift(audio: np.ndarray, sr: int, spans: list[WordSpan], config: WarpConfig) -> np.ndarray:
    if not spans or not config.emphasis_db:
        return audio
    gain_db = np.zeros(len(audio))
    for w in spans:
        a, b = int(w.start * sr), min(int(w.end * sr), len(audio))
        if b > a:
            ramp = max(1, min(int(config.gain_ramp_s * sr), (b - a) // 2))
            n = np.arange(b - a)
            gain_db[a:b] = config.emphasis_db * np.clip(np.minimum(n, b - a - 1 - n) / ramp, 0, 1)
    return (audio * 10 ** (gain_db / 20)).astype(np.float32)


def apply_markup(
    audio: np.ndarray,
    sr: int,
    timing: Timing,
    doc: MarkupDoc,
    config: WarpConfig | None = None,
    backend: WarpBackend | None = None,
) -> WarpResult:
    """Apply every tag in `doc` to `audio`. `timing` describes `audio`, with offsets into doc.plain_text."""
    config = config or WarpConfig()
    audio = np.asarray(audio, dtype=np.float32)
    duration = len(audio) / sr
    timing = _fit_timing(timing, duration)
    plan = _Plan(timing, doc, config, duration, find_pauses(audio, sr, min_s=0.02))
    time_map, f0_edit = plan.time_map(), plan.f0_edit()

    out, warped = audio, timing
    if time_map or f0_edit:
        if backend is None:
            from . import get_backend

            backend = get_backend()
        out = backend.resynthesise(backend.analyse(audio, sr), time_map, f0_edit)
        src, dst = time_map_arrays(time_map, duration)
        warped = _map_timing(timing, lambda t, _: float(np.interp(t, src, dst)))

    cuts = _plan_cuts(out, sr, warped.words, plan.pause_requests())
    out, joins = _insert_silence(out, sr, cuts, config.fade_s) if cuts else (out, [])
    warped = _shifted(warped, cuts, len(out) / sr) if cuts else warped
    out = _lift(out, sr, [warped.words[i] for i in sorted(plan.emphasised)], config)
    if config.target_lufs is not None:
        out = normalise_loudness(out, sr, config.target_lufs, config.peak_dbfs)
    return WarpResult(out, sr, warped, joins, plan.warnings)
