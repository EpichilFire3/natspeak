"""Neural forced alignment: torchaudio's MMS_FA acoustic model over uroman-romanised text.

Importing this module does not import torch: the model is loaded on the first call that needs it, and only
the model's forward pass uses torch. The CTC alignment itself is numpy.

The MMS_FA weights are CC-BY-NC 4.0 (non-commercial). They are downloaded on first use, never bundled.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from natspeak.audio import read_wav, sha256_file
from natspeak.contracts import SyllableSpan, Timing, WordSpan
from natspeak.text import spoken as numbers
from natspeak.text.tokens import tokenize_words

from .aligners import _even_syllables, _interpolate, _syllables_in_words
from .segmenter import HOP_S, SONORANT, VOICED, Features, WordUnit, extract_features, word_units

SOURCE = "mms-fa"
LICENCE = "CC-BY-NC 4.0"
SAMPLE_RATE = 16_000
STRIDE = 320  # samples per CTC frame
FRAME_S = STRIDE / SAMPLE_RATE
THREADS = 6
CHUNK_S = 30.0  # longer clips go through the model in pieces, to bound memory
CONTEXT_S = 2.0
# The `labels` of torchaudio.pipelines.MMS_FA without the star; index 0 is the CTC blank.
LABELS = "-aienoutsrmkldghybpwcvjzf'qx"
LOW_CONFIDENCE = 0.2
SNAP_S = 0.040
MIN_NUCLEUS_S = 0.020
JOIN_S = 0.150  # the longest CTC gap that is still one boundary
TAIL_S = 0.160  # the longest reach from a CTC word end to the silence that follows
_LCODE = {"hi-IN": "hin", "mr-IN": "mar", "gu-IN": "guj", "en-IN": "eng"}
# How the letters of a spelled-out abbreviation (OTP, KYC) sound, so the model hears what is said.
_LETTER_NAMES = dict(
    zip(
        "abcdefghijklmnopqrstuvwxyz",
        "e bi si di i ef ji ech ai je ke el em en o pi kyu ar es ti yu vi dablyu eks vai zed".split(),
        strict=True,
    )
)


# English ordinals that are not just the number and "th".
_ORDINALS = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
             "nine": "ninth", "twelve": "twelfth"}  # fmt: skip


def extra_installed() -> bool:
    return all(importlib.util.find_spec(m) for m in ("torch", "torchaudio", "uroman"))


def weights_path() -> Path:
    """Where torch.hub keeps the downloaded weights. Does not import torch or download anything."""
    home = os.environ.get("TORCH_HOME")
    if not home:
        home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "torch"
    return Path(home) / "hub" / "checkpoints" / "model.pt"


# --- Text to model letters -----------------------------------------------------------------------


@dataclass(frozen=True)
class Letter:
    char: str  # one of LABELS
    word: int
    syllable: int  # index into the word's syllables


@lru_cache(maxsize=1)
def _uroman():
    from uroman import Uroman

    return Uroman()


def _edges(word: str, language: str) -> list[tuple[int, str]]:
    """(offset in word, romanised text), in order."""
    from uroman import RomFormat

    if word.isascii() and word.isupper() and len(word) <= 5:
        return [(i, _LETTER_NAMES.get(c.lower(), "")) for i, c in enumerate(word)]
    edges = _uroman().romanize_string(word, lcode=_LCODE.get(language), rom_format=RomFormat.EDGES)
    return [(e.start, e.txt) for e in edges]


def _ordinal_stem(unit: WordUnit, follower: WordUnit | None) -> str | None:
    """What the number of "17th" adds to its suffix: "seventeen", and "fir" for "1st". None for other words.

    The two are separate tokens, and voices read the pair in English whatever the language.
    """
    if follower is None or follower.text not in ("st", "nd", "rd", "th"):
        return None
    if follower.char_start != unit.char_end:
        return None
    digits = unit.spoken.replace(",", "")
    if not digits.isdecimal() or int(digits) > numbers.MAX_NUMBER:
        return None
    *head, last = numbers.cardinal(int(digits), "en-IN").split()
    ordinal = _ORDINALS.get(last) or (f"{last[:-1]}ieth" if last.endswith("y") else f"{last}th")
    return " ".join([*head, ordinal.removesuffix(follower.text)])


def romanise(units: list[WordUnit], language: str) -> list[Letter]:
    """The letters the model should hear, each tagged with its word and syllable.

    The spoken form of a word is romanised (25 -> पच्चीस), but the word index is that of the written token.
    A word with nothing to romanise has no letters.
    """
    out: list[Letter] = []
    for w, unit in enumerate(units):
        ends = np.cumsum([len(s) for s in unit.syllables])
        offset = 0  # position in the spoken words written without spaces, as the syllables are
        said, scale = unit.spoken or unit.text, 1.0
        stem = _ordinal_stem(unit, units[w + 1] if w + 1 < len(units) else None)
        if stem is not None:
            said = stem
            if language != "en-IN":  # the syllables are those of another language's word: share them out
                scale = ends[-1] / len(stem.replace(" ", ""))
        for spoken, _, _ in tokenize_words(said):
            for start, text in _edges(spoken, language):
                at = (offset + start) * scale
                syl = min(int(np.searchsorted(ends, at, side="right")), len(ends) - 1)
                out += [Letter(c, w, syl) for c in text.lower() if c in LABELS[1:]]
            offset += len(spoken)
    return out


# --- CTC forced alignment ------------------------------------------------------------------------


def ctc_align(log_probs: np.ndarray, targets: list[int], blank: int = 0) -> list[tuple[int, int, float]]:
    """Best CTC path through (frames, labels) log-probabilities.

    Returns (first frame, last frame + 1, mean log-probability) for each target.
    """
    n_frames, n = len(log_probs), len(targets)
    if not n:
        return []
    states = np.full(2 * n + 1, blank)
    states[1::2] = targets
    size = len(states)
    # A blank between two different letters may be skipped; between equal letters it may not.
    skip = np.zeros(size, bool)
    skip[3::2] = states[3::2] != states[1:-2:2]
    score = np.full(size, -np.inf)
    score[:2] = log_probs[0, states[:2]]
    back = np.zeros((n_frames, size), np.int8)  # how many states were advanced
    options = np.empty((3, size))
    for t in range(1, n_frames):
        options[:] = -np.inf
        options[0] = score
        options[1, 1:] = score[:-1]
        options[2, 2:] = np.where(skip[2:], score[:-2], -np.inf)
        back[t] = options.argmax(0)
        score = options.max(0) + log_probs[t, states]
    state = size - 1 if score[-1] >= score[-2] else size - 2
    if not np.isfinite(score[state]):
        raise ValueError(f"the audio is too short for the text: {n_frames} frames for {n} letters")
    frames: list[list[int]] = [[] for _ in range(n)]
    for t in range(n_frames - 1, -1, -1):
        if state % 2:
            frames[state // 2].append(t)
        state -= int(back[t, state])
    return [(f[-1], f[0] + 1, float(log_probs[f, targets[i]].mean())) for i, f in enumerate(frames)]


# --- Boundaries ----------------------------------------------------------------------------------


def voiced_frames(feats: Features) -> np.ndarray:
    """The segmenter's voicing decision per 5 ms frame, recovered from its class scores."""
    # For a frame with sound, score[VOICED] - score[SONORANT] = 1.5 * (1 - voicing) * weight.
    from .segmenter import EMISSION_WEIGHT

    gap = (feats.scores[:, VOICED] - feats.scores[:, SONORANT]) / (1.5 * EMISSION_WEIGHT)
    return ~feats.silent & (gap < 0.5)


def _transitions(mask: np.ndarray, rising: bool) -> np.ndarray:
    """Times at which mask switches on (rising) or off."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    return np.flatnonzero(np.diff(m) == (1 if rising else -1)) * HOP_S


def refine(
    times: list[tuple[float, float] | None],
    feats: Features,
    *,
    join: bool = True,
    snap: str = "off",
    window: float = SNAP_S,
) -> list[tuple[float, float] | None]:
    """Correct CTC word edges against the sound.

    join: two words with no silence between them meet where the spectrum changes most in the CTC gap, and
    a word before a silence lasts until the sound stops (CTC tends to end words early).
    snap: also move each edge to the nearest sound onset or offset within `window`: "energy" (silence),
    "voicing" (energy and voicing), or "off" (the default: snapping did not help on real speech).
    """
    out = list(times)
    if join:
        offsets = _transitions(~feats.silent, False)
        for i, span in enumerate(out):
            if span is None:
                continue
            start, end = span
            follower = out[i + 1] if i + 1 < len(out) else None
            limit = follower[0] if follower else feats.duration_s
            lo, hi = round(end / HOP_S), min(round(limit / HOP_S), feats.n)
            if follower and 0 < limit - end <= JOIN_S and not feats.silent[lo:hi].any():
                edge = (lo + int(np.argmax(feats.flux[lo : hi + 1]))) * HOP_S
                out[i], out[i + 1] = (start, edge), (edge, follower[1])
            elif i + 1 == len(out) or follower:  # not before a word that has no evidence
                tail = offsets[(offsets >= end) & (offsets <= min(end + TAIL_S, limit))]
                if len(tail):
                    out[i] = (start, float(tail[0]))
    if snap == "off":
        return out
    masks = [~feats.silent] + ([voiced_frames(feats)] if snap == "voicing" else [])
    onsets = np.concatenate([_transitions(m, True) for m in masks])
    offsets = np.concatenate([_transitions(m, False) for m in masks])

    def near(t: float, edges: np.ndarray, lo: float, hi: float) -> float:
        ok = edges[(np.abs(edges - t) <= window + 1e-9) & (edges >= lo) & (edges <= hi)]
        return float(ok[np.argmin(np.abs(ok - t))]) if len(ok) else t

    clock = 0.0
    for i, span in enumerate(out):
        if span is None:
            continue
        limit = next((s[0] for s in out[i + 1 :] if s is not None), feats.duration_s)
        a, b = span
        a = near(a, onsets, clock, b - FRAME_S)
        b = near(b, offsets, a + FRAME_S, max(limit, b))
        out[i] = (a, min(b, feats.duration_s))
        clock = out[i][1]
    return out


# --- Syllables -----------------------------------------------------------------------------------


def _vowel_letters(letters: list[tuple[Letter, float, float]]) -> list[tuple[float, float]]:
    vowels = [(a, b) for x, a, b in letters if x.char in "aeiou"]
    if not vowels:  # कृ romanises to "kr", and "my" has only a y
        vowels = [(a, b) for x, a, b in letters if x.char in "ry"] or [(letters[0][1], letters[0][2])]
    return vowels


def prior_syllables(
    feats: Features,
    unit: WordUnit,
    index: int,
    word: WordSpan,
    letters: list[tuple[Letter, float, float]],
) -> list[SyllableSpan] | None:
    """Syllables from the letter alignment: each starts at its first letter. The nucleus runs from its
    vowel letter to the next consonant, as far as the sound stays voiced; build_timing keeps this only
    where the segmenter's nucleus falls outside the syllable.

    None when some syllable has no letter.
    """
    groups = [[x for x in letters if x[0].syllable == j] for j in range(len(unit.syllables))]
    if not all(groups):
        return None
    starts = [word.start] + [min(max(g[0][1], word.start), word.end) for g in groups[1:]]
    edges = np.maximum.accumulate(starts + [word.end]).tolist()
    voiced = voiced_frames(feats)
    out = []
    for j, (group, a, b) in enumerate(zip(groups, edges[:-1], edges[1:], strict=True)):
        vowels = _vowel_letters(group)
        onset = min(max(vowels[0][0], a), b)
        after = next((s for x, s, _ in group if s >= vowels[-1][1] and x.char not in "aeiou"), b)
        limit = min(max(after, onset), b)
        lo, hi = round(onset / HOP_S), min(round(limit / HOP_S), feats.n)
        run = np.flatnonzero(voiced[lo:hi])
        if len(run):
            start, end = (lo + run[0]) * HOP_S, (lo + run[-1] + 1) * HOP_S
        else:
            start, end = onset, limit
        start = min(max(start, a), b)
        out.append(
            SyllableSpan(
                akshara=unit.syllables[j],
                word_index=index,
                start=a,
                end=b,
                nucleus_start=start,
                nucleus_end=min(max(end, start), b),
            )
        )
    return out


# --- Assembly ------------------------------------------------------------------------------------


def build_timing(
    log_probs: np.ndarray,
    units: list[WordUnit],
    letters: list[Letter],
    feats: Features,
    *,
    join: bool = True,
    snap: str = "off",
    syllable_prior: bool = True,
) -> Timing:
    """Turn the model's frame log-probabilities into a Timing. No torch needed."""
    spans = ctc_align(log_probs, [LABELS.index(x.char) for x in letters])
    duration = feats.duration_s
    timed = [
        (x, min(a * FRAME_S, duration), min(b * FRAME_S, duration))
        for x, (a, b, _) in zip(letters, spans, strict=True)
    ]
    per_word: list[list[int]] = [[] for _ in units]
    for k, x in enumerate(letters):
        per_word[x.word].append(k)
    raw = [(timed[ks[0]][1], timed[ks[-1]][2]) if ks else None for ks in per_word]
    edges = refine(raw, feats, join=join, snap=snap)
    confidence = [float(np.exp(np.mean([spans[k][2] for k in ks]))) if ks else 0.0 for ks in per_word]
    words = _interpolate(
        units,
        [None if e is None else (*e, c) for e, c in zip(edges, confidence, strict=True)],
        duration,
    )

    voiced = voiced_frames(feats)
    warnings = []
    for i, w in enumerate(words):
        if w.interpolated:
            why = "nothing the model can read" if not per_word[i] else "no room left in the audio"
            warnings.append(f"word {i} {w.text!r}: {why}, times are interpolated")
        elif not voiced[round(w.start / HOP_S) : round(w.end / HOP_S)].any():
            warnings.append(f"word {i} {w.text!r}: no voiced sound where it was placed")
        elif w.confidence < LOW_CONFIDENCE:
            warnings.append(f"word {i} {w.text!r}: weak evidence (confidence {w.confidence:.2f})")

    syllables: list[SyllableSpan] = []
    for i, (unit, word) in enumerate(zip(units, words, strict=True)):
        if word.interpolated:
            syllables += _even_syllables(unit, i, word.start, word.end)
            continue
        got = [s.model_copy(update={"word_index": i}) for s in _syllables_in_words(feats, [unit], [word])]
        mine = [timed[k] for k in per_word[i]]
        prior = prior_syllables(feats, unit, i, word, mine) if syllable_prior and mine else None
        if prior:  # syllable edges from the letters, nuclei from the sound
            for letters_only, heard in zip(prior, got, strict=True):
                a = max(letters_only.start, heard.nucleus_start)
                b = min(letters_only.end, heard.nucleus_end)
                if b - a >= MIN_NUCLEUS_S:
                    letters_only.nucleus_start, letters_only.nucleus_end = a, b
            got = prior
        syllables += got
    return Timing(words=words, syllables=syllables, source=SOURCE, warnings=warnings)


# --- Model ---------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _model():
    if not extra_installed():
        raise RuntimeError("the mms aligner needs the neural extra: uv sync --extra neural --inexact")
    import torch
    from torchaudio.pipelines import MMS_FA

    torch.set_num_threads(THREADS)
    return MMS_FA.get_model(with_star=False).eval()


def emissions(audio: np.ndarray, sr: int) -> np.ndarray:
    """(frames, labels) log-probabilities for mono audio at any rate."""
    import torch

    x = np.asarray(audio, np.float32)
    if sr != SAMPLE_RATE:
        g = np.gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
    if len(x) < 400:  # the model's receptive field
        x = np.pad(x, (0, 400 - len(x)))
    model = _model()
    size, context = int(CHUNK_S * SAMPLE_RATE), int(CONTEXT_S * SAMPLE_RATE)
    out = []
    for start in range(0, len(x), size):
        lo = max(start - context, 0)
        piece = x[lo : start + size + context]
        if len(piece) < 400:
            break
        with torch.inference_mode():
            frames = model(torch.from_numpy(np.ascontiguousarray(piece))[None])[0][0]
            frames = torch.log_softmax(frames, dim=-1).numpy()
        first = (start - lo) // STRIDE
        last = first + size // STRIDE if start + size < len(x) else len(frames)
        out.append(frames[first:last])
    return np.concatenate(out)


class MmsAligner:
    """MMS_FA word times, corrected against the sound, with syllable edges from the letter alignment."""

    name = SOURCE

    def __init__(self, join: bool = True, snap: str = "off", syllable_prior: bool = True):
        if snap not in ("energy", "voicing", "off"):
            raise ValueError(f"unknown snap mode {snap!r}")
        self.join, self.snap, self.syllable_prior = join, snap, syllable_prior

    def align(self, audio_path: Path, text: str, language: str) -> Timing:
        audio, sr = read_wav(audio_path)
        timing = self.align_array(audio, sr, word_units(text, language), language)
        timing.audio_sha256 = sha256_file(audio_path)
        return timing

    def align_array(self, audio: np.ndarray, sr: int, units: list[WordUnit], language: str) -> Timing:
        if not units:
            return Timing(source=self.name, warnings=["the text has no words"])
        if not len(audio):
            raise ValueError("the audio is empty")
        feats = extract_features(audio, sr)
        letters = romanise(units, language)
        if not letters:
            raise ValueError("the text has nothing the model can read")
        return build_timing(
            emissions(audio, sr),
            units,
            letters,
            feats,
            join=self.join,
            snap=self.snap,
            syllable_prior=self.syllable_prior,
        )
