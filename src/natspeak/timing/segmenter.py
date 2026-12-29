"""Offline forced alignment from the text and the audio alone.

A hidden semi-Markov model: each syllable is onset + nucleus + coda, with an optional pause after
every word. Dynamic programming finds the segment edges that best explain energy, voicing and
spectral change, under broad duration priors scaled to the clip's own speaking rate.
Punctuation makes a pause more likely; silence in the audio decides.

The constants are general phonetic priors, not taken from any provider.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import percentile_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

from natspeak.text.akshara import parse_aksharas
from natspeak.text.normalize import spoken_tokens
from natspeak.text.schwa import syllables
from natspeak.text.tokens import tokenize_words

HOP_S = 0.005
WINDOW_S = 0.020
ANALYSIS_SR = 16_000
MIN_FRAMES = 2
MIN_PAUSE_FRAMES = 12
DURATION_SIGMA = 0.40
EMISSION_WEIGHT = 0.35
FLUX_WEIGHT = 3.0
PAUSE_COST = {True: 0.0, False: 6.0}  # keyed by "punctuation in the gap"
NO_PAUSE_COST = {True: 2.0, False: 0.0}

SONORANT, SIBILANT, STOP, VOICED, VOWEL, CLOSE_VOWEL, SILENCE = range(7)
CLOSE_VOWEL_DB = 8.0  # /i/ and /u/ carry less energy in the 400-3500 Hz band than open vowels
_CLASS = {
    **dict.fromkeys("मनणङञलळरऱयवmnlrwyv", SONORANT),
    **dict.fromkeys("शषसचछszcxj", SIBILANT),
    **dict.fromkeys("गघजझडढदधबभहgdbh", VOICED),
}
_LONG = set("आाईीऊूएेऐैओोऔौऑॉ")
_CLOSE = set("िीुूृइईउऊऋiyu")
_PAUSE_PUNCT = re.compile(r"[।॥.?!…,;:\u2013\u2014\n]")


@dataclass
class Features:
    scores: np.ndarray  # (frames, 7 classes), log-likelihood-like, <= 0
    flux: np.ndarray  # spectral change at each frame edge, 0..1 (frames + 1)
    silent: np.ndarray
    duration_s: float
    rel: np.ndarray  # dB in the 400-3500 Hz band, relative to the vowels nearby

    @property
    def n(self) -> int:
        return len(self.scores)


@dataclass
class Segment:
    kind: int
    expected_s: float
    word: int
    syllable: int
    part: str  # onset, nucleus, coda


@dataclass
class WordUnit:
    text: str
    char_start: int
    char_end: int
    syllables: list[str]
    pause_after: bool
    spoken: str = ""  # the words it is read as: डॉ -> डॉक्टर, 25 -> पच्चीस


def word_units(text: str, language: str) -> list[WordUnit]:
    """One unit per token of the text, with the syllables of its spoken form."""
    toks = spoken_tokens(text, language)
    out = []
    for i, t in enumerate(toks):
        last = i + 1 == len(toks)
        gap = "." if last else "" if toks[i + 1].glued else text[t.resume : toks[i + 1].char_start]
        syls = [s for w, _, _ in tokenize_words(t.text) for s in syllables(w, language)]
        word = text[t.char_start : t.char_end]
        out.append(
            WordUnit(word, t.char_start, t.char_end, syls or [word], bool(_PAUSE_PUNCT.search(gap)), t.text)
        )
    return out


def extract_features(audio: np.ndarray, sr: int) -> Features:
    """Frame features. Works on a 16 kHz copy; the times are unaffected."""
    x = np.asarray(audio, float)
    duration = len(x) / sr
    if sr != ANALYSIS_SR:
        g = np.gcd(sr, ANALYSIS_SR)
        x = resample_poly(x, ANALYSIS_SR // g, sr // g)
    hop, win = int(HOP_S * ANALYSIS_SR), int(WINDOW_S * ANALYSIS_SR)
    n = max(1, int(np.ceil(len(x) / hop)))

    def frames(sig, size):
        """Frames centred on the middle of each hop."""
        pad = np.pad(sig, (size, size + hop))
        starts = np.arange(n) * hop + hop // 2 - size // 2 + size
        return pad[starts[:, None] + np.arange(size)]

    spec = np.abs(np.fft.rfft(frames(x, win) * np.hanning(win), 512)) ** 2 / win
    freq = np.fft.rfftfreq(512, 1 / ANALYSIS_SR)

    def band(lo, hi):
        return 10 * np.log10(spec[:, (freq >= lo) & (freq < hi)].sum(1) + 1e-9)

    total, mid, high = band(60, 8000), band(400, 3500), band(3500, 8000)

    # Voicing: normalised autocorrelation peak over 70-400 Hz of the low-passed signal.
    low = sosfiltfilt(butter(3, 900, fs=ANALYSIS_SR, output="sos"), x) if len(x) > 30 else x
    size = int(0.035 * ANALYSIS_SR)
    fr = frames(low, size)
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr * np.hanning(size), 2048)) ** 2)
    wac = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(size), 2048)) ** 2)
    lags = slice(ANALYSIS_SR // 400, ANALYSIS_SR // 70)
    voicing = np.clip((ac[:, lags] / (wac[lags] / wac[0])).max(1) / (ac[:, 0] + 1e-9), 0, 1)
    voicing = np.clip((voicing - 0.35) / 0.45, 0, 1)

    peak = np.percentile(total, 95)
    floor = np.percentile(total, 2)
    # The -50 limit (about -60 dBFS) catches digital silence.
    sil_level = max(peak - 40, min(floor + 10, peak - 22), -50)
    silent = total < sil_level
    voicing[silent] = 0

    loud = np.where(silent, np.nan, mid)
    filled = np.where(np.isnan(loud), np.nanmedian(loud) if (~silent).any() else 0, mid)
    ref = np.maximum(percentile_filter(filled, 85, size=int(1.2 / HOP_S)), np.percentile(filled, 85) - 8)
    rel = mid - ref  # about 0 in vowels, lower in consonants
    open_ = np.clip((rel + 7) / 6, -2, 2)  # above 0: as open as a vowel
    hiss = np.clip((high - mid + 3) / 5, -2, 2)  # above 0: more energy high up than in the middle
    quiet = np.clip((sil_level - total) / 4, -3, 1)

    s = np.zeros((n, 7))
    s[:, VOWEL] = -2 * np.clip(-open_ + 0.5, 0, 2) - 2 * (1 - voicing)
    close_open = np.clip((rel + 7 + CLOSE_VOWEL_DB) / 6, -2, 2)
    s[:, CLOSE_VOWEL] = -2 * np.clip(-close_open + 0.5, 0, 2) - 2 * (1 - voicing)
    closed = -2 * np.clip(open_ + 0.5, 0, 2)
    # A close vowel is as quiet in this band as some consonants, so a voiced consonant has to be quieter
    # still; otherwise it takes over the end of a preceding /i/ (दादी|ने).
    murmur = np.minimum(closed, -2 * np.clip(close_open + 0.5, 0, 2) * 0.5)
    s[:, SONORANT] = murmur - 2 * (1 - voicing)
    s[:, SIBILANT] = closed - 1.5 * np.clip(0.5 - hiss, 0, 2)
    s[:, STOP] = closed - 1.5 * voicing
    s[:, VOICED] = murmur - 0.5 * (1 - voicing)
    s[:, [SONORANT, SIBILANT]] -= silent[:, None] * 1.5
    s[:, [STOP, VOICED]] -= silent[:, None] * 0.3
    s[:, SILENCE] = -2 * np.clip(-quiet, 0, 3)

    edges = np.geomspace(100, 7800, 15)
    bands = np.stack(
        [
            band(a, b) if ((freq >= a) & (freq < b)).any() else band(a, a + 40)
            for a, b in zip(edges, edges[1:], strict=False)
        ],
        1,
    )
    bands = np.maximum(bands, sil_level - 15)
    k = 4
    c = np.vstack([np.zeros(bands.shape[1]), np.cumsum(np.pad(bands, ((k, k), (0, 0)), mode="edge"), 0)])
    i = np.arange(n + 1) + k
    diff = (c[np.minimum(i + k, len(c) - 1)] - 2 * c[i] + c[i - k]) / k
    flux = np.sqrt((diff**2).mean(1))
    flux = np.clip(flux / (np.percentile(flux, 95) + 1e-9), 0, 1)
    return Features(s * EMISSION_WEIGHT, flux, silent, duration, rel)


def _consonant_class(cluster: list[str]) -> int:
    """The class of the cluster's most audible member."""
    kinds = [_CLASS.get(c[0].lower(), STOP) for c in cluster]
    return SIBILANT if SIBILANT in kinds else kinds[0]


def _parts(syl: str) -> tuple[list[str], bool, bool, list[str]]:
    """(onset consonants, vowel is long, vowel is close, coda consonants).

    Nasalisation counts as part of the vowel.
    """
    if re.match(r"[A-Za-z\u00c0-\u024f]", syl):
        m = re.match(r"([^aeiouy\u00e0-\u024f]*)([aeiouy\u00e0-\u024f]*)(.*)", syl.lower())
        coda = re.sub(r"e$|[^a-z]", "", m[3])
        return list(m[1]), len(m[2]) > 1, m[2][:1] in ("i", "y", "u"), list(coda)
    onset, coda, long, close, seen = [], [], False, False, False
    for a in parse_aksharas(syl):
        if seen:
            coda += a.consonants
        else:
            onset += a.consonants
            if a.has_vowel:
                seen = True
                long = bool(set(a.matra) & _LONG) or a.modified
                close = bool(set(a.matra) & _CLOSE)
    return onset, long, close, coda


def _cluster_s(cluster: list[str]) -> float:
    return 0.065 + 0.030 * (min(len(cluster), 3) - 1)


def _segments(words: list[WordUnit]) -> list[Segment]:
    out = []
    for w, unit in enumerate(words):
        for j, syl in enumerate(unit.syllables):
            onset, long, close, coda = _parts(syl)
            final = unit.pause_after and j + 1 == len(unit.syllables)
            if onset:
                out.append(Segment(_consonant_class(onset), _cluster_s(onset), w, j, "onset"))
            length = (0.140 if long else 0.090) * (1.3 if final else 1)
            out.append(Segment(CLOSE_VOWEL if close else VOWEL, length, w, j, "nucleus"))
            if coda:
                out.append(Segment(_consonant_class(coda), _cluster_s(coda), w, j, "coda"))
    return out


def segment(
    feats: Features, words: list[WordUnit], lo: int = 0, hi: int | None = None, pauses: bool = True
) -> list[tuple[Segment, int, int]] | None:
    """Place every segment in frames lo..hi. Returns None when the audio is too short for the text.

    With pauses=False the segments fill the range exactly (used inside one known word).
    """
    hi = feats.n if hi is None else hi
    segs = _segments(words)
    n = hi - lo
    if not segs or n < len(segs) * MIN_FRAMES:
        return None
    cum = np.vstack([np.zeros(7), np.cumsum(feats.scores[lo:hi], 0)])
    bonus = FLUX_WEIGHT * feats.flux[lo : hi + 1]
    voiced_time = (~feats.silent[lo:hi]).sum() if pauses else n
    scale = float(np.clip(voiced_time / sum(s.expected_s / HOP_S for s in segs), 0.3, 4.0))

    def pause(best, cost):
        """Best score at each edge when a silence of at least the minimum length ends there."""
        run = best - cum[:, SILENCE]
        idx = np.arange(n + 1)
        top = np.maximum.accumulate(run)
        src = np.maximum.accumulate(np.where(run >= top, idx, 0))
        out, back = np.full(n + 1, -np.inf), np.zeros(n + 1, int)
        m = MIN_PAUSE_FRAMES
        if n >= m:
            out[m:] = top[:-m] + cum[m:, SILENCE] - cost
            back[m:] = src[:-m]
        return out, back

    best = np.full(n + 1, -np.inf)
    best[0] = 0.0
    start = np.arange(n + 1)  # where the pause before this edge began
    if pauses:
        # Silence before the first word is free and may have any length.
        best = cum[:, SILENCE].copy()
        start = np.zeros(n + 1, int)
    trace = []
    for k, seg in enumerate(segs):
        mean = max(seg.expected_s / HOP_S * scale, MIN_FRAMES)
        dmax = min(n, int(mean * 4) + 4)
        d = np.arange(MIN_FRAMES, dmax + 1)
        prior = -0.5 * (np.log(d / mean) / DURATION_SIGMA) ** 2
        base = best - cum[:, seg.kind]
        cand = np.full((len(d), n + 1), -np.inf)
        for r, dur in enumerate(d):
            cand[r, dur:] = base[: n + 1 - dur] + prior[r]
        pick = cand.argmax(0)
        new = cand[pick, np.arange(n + 1)] + cum[:, seg.kind] + bonus
        trace.append((d[pick], start))
        best, start = new, np.arange(n + 1)
        last = k + 1 == len(segs)
        if pauses and not last and segs[k + 1].word != seg.word:
            punct = words[seg.word].pause_after
            with_pause, back = pause(new, PAUSE_COST[punct])
            without = new - NO_PAUSE_COST[punct]
            use = with_pause > without
            best = np.where(use, with_pause, without)
            start = np.where(use, back, start)
    if pauses:
        t = int(np.argmax(best + cum[-1, SILENCE] - cum[:, SILENCE]))
    else:
        t = n
    if not np.isfinite(best[t]):
        return None
    out = []
    for seg, (dur, before) in zip(reversed(segs), reversed(trace), strict=True):
        a = t - int(dur[t])
        out.append((seg, lo + a, lo + t))
        t = int(before[a])
    return out[::-1]


def expected_nuclei(words: list[WordUnit]) -> int:
    """Syllables that should show as separate energy peaks: a vowel right after a vowel does not."""
    n, after_vowel = 0, False
    for s in _segments(words):
        if s.part == "nucleus":
            n += not after_vowel
            after_vowel = True
        else:
            after_vowel = False
        if (
            s.part == "nucleus"
            and words[s.word].pause_after
            and s.syllable + 1 == len(words[s.word].syllables)
        ):
            after_vowel = False
    return n


def count_nuclei(feats: Features) -> int:
    """Voiced energy peaks in the audio, counted without the text."""
    level = uniform_filter1d(np.maximum(feats.rel, -35), 5)
    level = np.where(feats.silent, -35, level)
    peaks, _ = find_peaks(np.pad(level, 1, constant_values=-35), prominence=4, distance=int(0.06 / HOP_S))
    voiced = feats.scores[:, SONORANT] - feats.scores[:, STOP]
    return int(sum(voiced[p - 1] > 0 for p in peaks))
