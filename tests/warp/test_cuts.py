"""Where a pause is opened, and what the cut takes off the words beside it. Measured on the output audio."""

import numpy as np
import pytest

from natspeak.analysis.measures import find_pauses
from natspeak.audio import write_wav
from natspeak.contracts import SynthRequest, Timing, WordSpan
from natspeak.providers.synthetic import SyntheticProvider
from natspeak.quality.clicks import detect_clicks
from natspeak.quality.loudness import normalise_loudness
from natspeak.text.testset import load_testset
from natspeak.timing.aligners import get_aligner
from natspeak.warp import parse
from natspeak.warp.apply import apply_markup

SR = 24000


def synth(text, language="hi-IN"):
    r = SyntheticProvider().render(
        SynthRequest(provider="synthetic", model="synthetic-v1", text=text, language=language)
    )
    return r.audio, r.sr, r.timing


def e2e_line(item_id, tmp_path):
    """A line of scripts/e2e.py with its markup, and word timings from the offline aligner."""
    item = next(i for i in load_testset() if i.id == item_id)
    w = item.unpunctuated.split()
    doc = parse(
        f"{w[0]} {w[1]} [pause 600ms] {{pitch +3st}}{w[2]} {w[3]}{{/pitch}} [pause 400ms] {w[4]} {w[5]} // "
        f"*{w[6]}* [pause 300ms] {{rate 0.85}}{' '.join(w[7:])}{{/rate}}"
    )
    audio, sr, truth = synth(doc.plain_text, item.language)
    audio = normalise_loudness(audio, sr)
    write_wav(tmp_path / "line.wav", audio, sr)
    aligned = get_aligner("segmenter").align(tmp_path / "line.wav", doc.plain_text, item.language)
    return audio, sr, doc, truth, aligned


def test_aligned_timing_leaves_no_tick_before_a_pause(tmp_path):
    """The aligner puts the start of a burst a few ms late here; the pause used to keep a sliver of it."""
    audio, sr, doc, _, aligned = e2e_line("hi-02", tmp_path)
    res = apply_markup(audio, sr, aligned, doc)
    clicks = detect_clicks(res.audio, sr, res.joins)
    assert clicks.passed, clicks


def test_phrase_syllable_keeps_its_length_after_the_cut(tmp_path):
    audio, sr, doc, truth, aligned = e2e_line("hi-01", tmp_path)
    res = apply_markup(audio, sr, aligned, doc)
    pauses = find_pauses(res.audio, sr)
    syllable = [s for s in truth.syllables if s.word_index == 5][-1]
    unchanged = syllable.start - truth.words[4].start
    measured = pauses[2][0] - pauses[1][1] - unchanged
    assert measured == pytest.approx(1.3 * syllable.duration, abs=0.025)


def noise_between_vowels(noise_db, boundary_error):
    """A vowel, then a word that starts with 80 ms of consonant noise; the timed boundary is off."""
    t = np.arange(int(0.4 * SR)) / SR
    vowel = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 8)) * 0.1
    noise = np.random.default_rng(1).standard_normal(int(0.08 * SR))
    noise *= np.sqrt(np.mean(vowel**2)) * 10 ** (noise_db / 20)
    audio = np.concatenate([vowel, noise, vowel]).astype(np.float32)
    ramp = np.linspace(0, 1, int(0.01 * SR), dtype=np.float32)  # no click at either end of the clip
    audio[: len(ramp)] *= ramp
    audio[-len(ramp) :] *= ramp[::-1]
    onset, edge = 0.4, 0.4 + boundary_error
    words = [
        WordSpan(text="आज", char_start=0, char_end=2, start=0.0, end=edge),
        WordSpan(text="कल", char_start=3, char_end=5, start=edge, end=len(audio) / SR),
    ]
    return audio, onset, Timing(source="provider", words=words)


@pytest.mark.parametrize("noise_db", [-3, -14])  # -14 is quiet enough to look like a dip in level
@pytest.mark.parametrize("error", [-0.03, -0.005, 0.004, 0.03])
def test_cut_stays_off_the_next_words_consonant(noise_db, error):
    audio, onset, timing = noise_between_vowels(noise_db, error)
    res = apply_markup(audio, SR, timing, parse("आज [pause 400ms] कल"))
    clicks = detect_clicks(res.audio, SR, res.joins)
    assert clicks.passed, clicks
    ((start, end),) = find_pauses(res.audio, SR)
    assert end - start == pytest.approx(0.4, abs=0.03)
    assert start == pytest.approx(onset, abs=0.02)  # the whole consonant is after the pause


def perturbed(timing, rng, jitter, duration):
    """Move every word and syllable boundary by up to `jitter`, keeping their order."""
    old = sorted({t for s in [*timing.words, *timing.syllables] for t in (s.start, s.end)})
    new = np.maximum.accumulate(np.array(old) + rng.uniform(-jitter, jitter, len(old)))
    new = np.clip(new, 0.0, duration)

    def move(item, *names):
        update = {n: float(np.interp(getattr(item, n), old, new)) for n in ("start", "end", *names)}
        return item.model_copy(update=update)

    out = timing.model_copy(
        update={
            "words": [move(w) for w in timing.words],
            "syllables": [move(s, "nucleus_start", "nucleus_end") for s in timing.syllables],
            "phonemes": [],
        }
    )
    return Timing.model_validate(out.model_dump())


@pytest.mark.parametrize("seed", range(8))
def test_pause_survives_timing_that_is_30ms_off(seed):
    words = "आज मौसम बहुत अच्छा है हम सब बाज़ार जाकर ताज़ी सब्ज़ी खरीदेंगे".split()
    audio, sr, timing = synth(" ".join(words))
    rng = np.random.default_rng(seed)
    for gap in range(1, len(words)):
        doc = parse(f"{' '.join(words[:gap])} [pause 400ms] {' '.join(words[gap:])}")
        res = apply_markup(audio, sr, perturbed(timing, rng, 0.03, len(audio) / sr), doc)
        clicks = detect_clicks(res.audio, sr, res.joins)
        assert clicks.passed, (gap, clicks)
        near = [b - a for a, b in find_pauses(res.audio, sr) if a < res.joins[-1] and b > res.joins[0]]
        assert near == [pytest.approx(0.4, abs=0.03)], gap
