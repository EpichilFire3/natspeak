"""Speech-like audio with exact ground truth, for testing everything downstream without a vendor.

A glottal pulse train with one continuous phase runs through fixed formant filters; smooth gain curves choose
which vowel, murmur or noise band is heard. Timing is exact because the gains are drawn from it.

Parameters: `pitch` (semitones) and `pace` (speed factor) work, `pitch_spans` shifts parts of the text, and
`loudness` is silently ignored on purpose, so the probe's verdicts can be tested.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from natspeak.contracts import SyllableSpan, SynthRequest, SynthResult, SynthStatus, Timing, WordSpan
from natspeak.text.akshara import to_devanagari

from ._common import failed, request_hash, resolve_out_dir, sha256_file, words_in, write_wav

SR = 24_000
PEAK = 10 ** (-6 / 20)
EDGE_S = 0.010  # gain ramp at every join
SHORT_PAUSE_S = 0.22
LONG_PAUSE_S = 0.45
LEAD_S = 0.10  # silence before the first word and after the last

_FORMANTS = {  # (Hz, bandwidth) triples
    "a": ((700, 90), (1220, 110), (2500, 160)),
    "i": ((310, 60), (2200, 120), (2950, 180)),
    "u": ((340, 60), (900, 100), (2350, 160)),
    "e": ((470, 70), (1900, 120), (2550, 170)),
    "o": ((490, 70), (950, 100), (2450, 160)),
    "m": ((260, 60), (1100, 200), (2200, 250)),  # voiced consonants
}
_VOWELS = {
    **dict.fromkeys("अआाॉऑaA", "a"), **dict.fromkeys("इईिीऋृiIyY", "i"), **dict.fromkeys("उऊुूuU", "u"),
    **dict.fromkeys("एऐेैॅऍeE", "e"), **dict.fromkeys("ओऔोौoO", "o"),
}
_LONG = set("आाईीऊूएेऐैओोऔौऑॉ")
_SONORANT = set("मनणङञलळरयवmnlrwyv")
_VOICED = set("गघजझडढदधबभड़ढ़gjdbz") | _SONORANT
_SIBILANT = set("शषसzsxcछच")
_MARKS = set("ंँः़\u200c\u200d")
_LONG_PUNCT = re.compile(r"[।॥.?!…\n]")
_SHORT_PUNCT = re.compile(r"[,;:—–]")


@dataclass
class _Syllable:
    text: str
    word: int
    char_start: int
    char_end: int
    onset: str
    vowel: str
    long: bool
    coda: str
    start: float = 0.0
    nucleus_start: float = 0.0
    nucleus_end: float = 0.0
    end: float = 0.0


@dataclass
class Rendered:
    audio: np.ndarray
    sr: int
    timing: Timing
    f0: np.ndarray  # exact F0 in Hz per sample, defined in silence too
    pauses: list[tuple[float, float]] = field(default_factory=list)  # pauses between words


def naive_syllables(word: str) -> list[str]:
    """Split on vowels, ignoring schwa deletion. Used until text/schwa.py is available."""
    if re.search(r"[\u0900-\u097F]", word):
        cons = r"[\u0915-\u0939\u0958-\u095F]\u093C?"
        pat = rf"(?:{cons}\u094D[\u200c\u200d]?)*{cons}\u094D?[\u0900-\u0903\u093A-\u094C\u200c\u200d]*"
        parts = re.findall(rf"{pat}|.[\u0900-\u0903\u093C]*", word, flags=re.S)
    else:
        parts = re.findall(r"[^aeiouyAEIOUY]*[aeiouyAEIOUY]+(?:[^aeiouyAEIOUY]+$)?|.+", word, flags=re.S)
    return parts or [word]


def _syllables(word: str, language: str) -> list[str]:
    try:
        from natspeak.text.schwa import syllables
    except ImportError:
        return naive_syllables(word)
    return syllables(word, language) or [word]


def _parse(syl: str) -> tuple[str, str, bool, str]:
    """Split a syllable into (onset, vowel class, is long, coda). The letter tables above cover
    Devanagari and Latin; Gujarati is read through its Devanagari twins."""
    syl = to_devanagari(syl)
    for i, ch in enumerate(syl):
        if ch in _VOWELS:
            j = i + 1
            while j < len(syl) and (syl[j] in _VOWELS or syl[j] in _MARKS):
                j += 1
            return syl[:i], _VOWELS[ch], ch in _LONG or j - i > 1, syl[j:]
    # No written vowel: the inherent one follows the first consonant that has no virama.
    i = 1
    while i < len(syl) and syl[i] in "़्":
        i += 2 if syl[i] == "्" else 1
    i = min(i, len(syl))
    return syl[:i], "a", False, syl[i:]


def _consonants(s: str) -> str:
    return "".join(c for c in s if c.isalnum())


class _Rejected(ValueError):
    pass


def _number(params: dict, name: str, default: float, lo: float, hi: float) -> float:
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int | float) or not lo <= value <= hi:
        raise _Rejected(f"{name} must be a number from {lo:g} to {hi:g}, got {value!r}")
    return float(value)


def _spans(params: dict) -> list[tuple[int, int, float]]:
    spans = params.get("pitch_spans")
    if spans is None:
        return []
    if not isinstance(spans, list | tuple):
        raise _Rejected(f"pitch_spans must be a list, got {spans!r}")
    out = []
    for item in spans:
        try:
            start, end, st = item
            span = (int(start), int(end), float(st))
            if not -24 <= span[2] <= 24:  # also false for NaN
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            raise _Rejected(
                f"pitch_spans items are [char_start, char_end, semitones from -24 to 24], got {item!r}"
            ) from None
        out.append(span)
    return out


def _add_gain(gain: np.ndarray, start: float, end: float, level: float, fade_in, fade_out) -> None:
    """Add a smooth plateau. Ramps next to silence stay inside the span; ramps at joins are centred."""
    edge = min(EDGE_S, (end - start) / 2)
    a0, a1 = (start, start + edge) if fade_in else (start - edge / 2, start + edge / 2)
    b0, b1 = (end - edge, end) if fade_out else (end - edge / 2, end + edge / 2)
    lo, hi = max(0, int(a0 * SR)), min(len(gain), int(b1 * SR) + 2)
    t = np.arange(lo, hi) / SR
    up = np.clip((t - a0) / (a1 - a0), 0, 1)
    down = np.clip((b1 - t) / (b1 - b0), 0, 1)
    gain[lo:hi] += level * (0.5 - 0.5 * np.cos(np.pi * up)) * (0.5 - 0.5 * np.cos(np.pi * down))


def _glottal(phase: np.ndarray) -> np.ndarray:
    """Differentiated Rosenberg pulse for a phase in cycles."""
    p = phase % 1.0
    opening, closing = 0.42, 0.18
    flow = np.where(
        p < opening,
        0.5 * (1 - np.cos(np.pi * p / opening)),
        np.where(p < opening + closing, np.cos(np.pi / 2 * (p - opening) / closing), 0.0),
    )
    return np.diff(flow, prepend=flow[:1])


def _formants(x: np.ndarray, bands) -> np.ndarray:
    for hz, bw in bands:
        r = np.exp(-np.pi * bw / SR)
        a = [1.0, -2 * r * np.cos(2 * np.pi * hz / SR), r * r]
        x = lfilter([sum(a)], a, x)  # unity gain at 0 Hz
    return x


class SyntheticProvider:
    name = "synthetic"
    models = ["synthetic-v1"]
    adapter_version = "1"

    def __init__(self, out_dir: Path | str | None = None, seed: int = 0):
        self.out_dir = out_dir
        self.seed = seed

    def estimate_cost(self, req: SynthRequest) -> float:
        return 0.0

    def synth(self, req: SynthRequest) -> SynthResult:
        t0 = time.perf_counter()
        key = request_hash(req, f"{self.adapter_version}-seed{self.seed}")
        try:
            r = self.render(req)
        except _Rejected as e:
            return failed(key, SynthStatus.rejected, str(e), 400)
        path = resolve_out_dir(self.out_dir) / f"{key}.wav"
        write_wav(path, r.audio, r.sr)
        r.timing.audio_sha256 = sha256_file(path)
        return SynthResult(
            request_hash=key, audio_path=path, sample_rate=r.sr, duration_s=len(r.audio) / r.sr,
            provider_timing=r.timing, latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def render(self, req: SynthRequest) -> Rendered:
        """Build the audio in memory, with the exact F0 curve and pauses as well as the timing."""
        pitch = _number(req.params, "pitch", 0.0, -24, 24)
        pace = _number(req.params, "pace", 1.0, 0.25, 4)
        spans = _spans(req.params)
        digest = hashlib.sha256(f"{self.seed}|{req.voice}|{req.text}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))

        words = words_in(req.text)
        if not words:
            raise _Rejected("text has no words to speak")
        gaps = [req.text[a[2] : b[1]] for a, b in zip(words, words[1:], strict=False)]
        gaps.append(req.text[words[-1][2] :])
        syls = self._layout_syllables(words, req.language)

        # Lay everything out in seconds, rounding each edge to a sample so the timing is exact.
        def q(t: float) -> float:
            return round(t * SR) / SR

        now = q(LEAD_S / pace)
        phrases: list[tuple[float, float, bool]] = []  # start, end, is question
        pauses: list[tuple[float, float]] = []
        phrase_start = now
        for i, s in enumerate(syls):
            last_in_word = i + 1 == len(syls) or syls[i + 1].word != s.word
            gap = gaps[s.word] if last_in_word else ""
            long_gap, short_gap = bool(_LONG_PUNCT.search(gap)), bool(_SHORT_PUNCT.search(gap))
            final = long_gap or short_gap or i + 1 == len(syls)
            jitter = rng.uniform(0.92, 1.08, 3)
            onset = jitter[0] * min(0.03 + 0.025 * len(_consonants(s.onset)), 0.08) if s.onset else 0.0
            vowel = jitter[1] * (0.17 if s.long else 0.10) * (1.25 if final else 1.0)
            n_coda = len(_consonants(s.coda))
            coda = jitter[2] * min(0.03 + 0.02 * n_coda, 0.08) if n_coda else 0.0
            s.start = now
            s.nucleus_start = q(now + onset / pace)
            s.nucleus_end = q(s.nucleus_start + vowel / pace)
            s.end = now = q(s.nucleus_end + coda / pace)
            if final:
                phrases.append((phrase_start, now, "?" in gap))
                if i + 1 < len(syls):
                    pause = (now, q(now + (LONG_PAUSE_S if long_gap else SHORT_PAUSE_S) / pace))
                    pauses.append(pause)
                    now = phrase_start = pause[1]
        n = round((now + LEAD_S / pace) * SR)

        f0 = self._f0(n, syls, phrases, spans, pitch)
        audio = self._voice(n, syls, f0, rng)
        timing = self._timing(words, syls)
        return Rendered(audio, SR, timing, f0, pauses)

    @staticmethod
    def _layout_syllables(words, language) -> list[_Syllable]:
        out = []
        for w, (word, start, end) in enumerate(words):
            parts = [p for p in _syllables(word, language) if p] or [word]
            total, seen = sum(map(len, parts)), 0
            for p in parts:
                # Exact when the syllables join back to the word, proportional otherwise.
                a = start + round(seen * (end - start) / total)
                seen += len(p)
                b = start + round(seen * (end - start) / total)
                out.append(_Syllable(p, w, a, b, *_parse(p)))
        return out

    @staticmethod
    def _f0(n, syls, phrases, spans, pitch) -> np.ndarray:
        t = np.arange(n) / SR
        st = np.interp(t, *zip(*[p for a, b, _ in phrases for p in ((a, 1.0), (b, -1.5))], strict=True))
        for a, b, question in phrases:
            if question:
                last = [s for s in syls if a <= s.start < b][-1]
                x = np.clip((t - last.start) / (b - last.start), 0, 1)
                rise = 7.0 * (3 * x**2 - 2 * x**3)
                after = np.clip((t - b) / 0.05, 0, 1)  # falls back during the silence
                st += rise * (1 - after)
        offset = np.zeros(n)
        for cs, ce, amount in spans:
            hit = [s for s in syls if s.char_start < ce and s.char_end > cs]
            if hit:
                a, b = hit[0].start, hit[-1].end
                offset += amount * np.clip(np.minimum((t - a) / 0.02 + 0.5, (b - t) / 0.02 + 0.5), 0, 1)
        return 130.0 * 2 ** ((st + offset + pitch) / 12)

    @staticmethod
    def _voice(n, syls, f0, rng) -> np.ndarray:
        source = _glottal(np.cumsum(f0) / SR)
        gains = {k: np.zeros(n) for k in _FORMANTS}
        noise_gain = {"burst": np.zeros(n), "hiss": np.zeros(n)}

        def consonant(text, start, end, first, last):
            head = _consonants(text)[:1].lower()
            voiced = head in _VOICED
            if voiced:
                _add_gain(gains["m"], start, end, 0.5, first, last)
            if head not in _SONORANT:
                band = "hiss" if head in _SIBILANT else "burst"
                _add_gain(noise_gain[band], start, end, 0.10 if voiced else 0.22, first, last)

        for i, s in enumerate(syls):
            first = i == 0 or syls[i - 1].end < s.start
            last = i + 1 == len(syls) or syls[i + 1].start > s.end
            has_onset, has_coda = s.nucleus_start > s.start, s.end > s.nucleus_end
            if has_onset:
                consonant(s.onset, s.start, s.nucleus_start, first, False)
            _add_gain(gains[s.vowel], s.nucleus_start, s.nucleus_end, 1.0,
                      first and not has_onset, last and not has_coda)
            if has_coda:
                consonant(s.coda, s.nucleus_end, s.end, False, last)

        out = np.zeros(n)
        for k, gain in gains.items():
            if gain.any():
                x = _formants(source, _FORMANTS[k])
                out += gain * x / np.sqrt(np.mean(x**2)) * 0.2
        noise = rng.standard_normal(n)
        for k, (lo, hi) in {"burst": (900, 4000), "hiss": (3500, 9000)}.items():
            x = sosfilt(butter(2, (lo, hi), "bandpass", fs=SR, output="sos"), noise)
            out += noise_gain[k] * x / np.sqrt(np.mean(x**2)) * 0.3
        out *= PEAK / np.abs(out).max()
        out += rng.standard_normal(n) * 10 ** (-85 / 20)  # a faint floor, as in a real recording
        return out.astype(np.float32)

    @staticmethod
    def _timing(words, syls) -> Timing:
        spans = []
        for w, (word, cs, ce) in enumerate(words):
            mine = [s for s in syls if s.word == w]
            start, end = mine[0].start, mine[-1].end
            spans.append(WordSpan(text=word, char_start=cs, char_end=ce, start=start, end=end))
        return Timing(
            words=spans,
            syllables=[
                SyllableSpan(akshara=s.text, word_index=s.word, start=s.start, end=s.end,
                             nucleus_start=s.nucleus_start, nucleus_end=s.nucleus_end)
                for s in syls
            ],
            source="synthetic",
        )
