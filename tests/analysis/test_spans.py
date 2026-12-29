"""Span measures against synthetic speech, whose timing, pauses and pitch are exact."""

import numpy as np
import pytest

from natspeak.analysis.spans import SPAN_MIN_PAUSE_S, active_level_dbfs, measure_span
from natspeak.channel.noise import make_noise
from natspeak.contracts import SyllableSpan, SynthRequest, Timing, WordSpan
from natspeak.providers.synthetic import SyntheticProvider

CASES = [  # language, text, the span to measure
    ("hi-IN", "आपका बिल, दो हज़ार पाँच सौ रुपये, कल तक भरना है।", "दो हज़ार पाँच सौ रुपये"),
    ("hi-IN", "नया नंबर है, नौ आठ, सात छह, पाँच चार, लिख लीजिए।", "नौ आठ, सात छह, पाँच चार"),
    ("mr-IN", "तुमचा हप्ता, तीन हजार रुपये, उद्या भरायचा आहे.", "तीन हजार रुपये"),
    ("en-IN", "The code is, four seven, one nine, please note it.", "four seven, one nine"),
    ("en-IN", "Your table is booked for seven thirty in the evening.", "seven thirty"),
]


def render(text, language="en-IN", **params):
    return SyntheticProvider().render(SynthRequest(
        provider="synthetic", model="synthetic-v1", language=language, text=text, params=params,
    ))


def span(r, text, part):
    at = text.index(part)
    return measure_span(r.audio, r.sr, r.timing, at, at + len(part))


@pytest.mark.parametrize("pace", [0.8, 1.0, 1.3])
@pytest.mark.parametrize(("language", "text", "part"), CASES)
def test_rate_and_pauses_match_the_truth(language, text, part, pace):
    r = render(text, language, pace=pace)
    a, b = text.index(part), text.index(part) + len(part)
    words = [i for i, w in enumerate(r.timing.words) if a <= w.char_start < b]
    start, end = r.timing.words[words[0]].start, r.timing.words[words[-1]].end
    syllables = [s for s in r.timing.syllables if s.word_index in words]
    inner = [q - p for p, q in r.pauses if start < p < end]
    before = [q - p for p, q in r.pauses if q == pytest.approx(start)]
    after = [q - p for p, q in r.pauses if p == pytest.approx(end)]

    m = span(r, text, part)
    assert (m.start_s, m.end_s) == (start, end)
    assert m.duration_s == pytest.approx(end - start)
    assert m.n_syllables == len(syllables)
    assert m.rate_syl_s == pytest.approx(len(syllables) / (end - start - sum(inner)), rel=0.05)
    assert list(m.inner_pauses_s) == pytest.approx(inner, abs=0.03)
    assert m.pause_before_s == pytest.approx(sum(before), abs=0.03)
    assert m.pause_after_s == pytest.approx(sum(after), abs=0.03)
    assert m.notes == ()


def test_pitch_and_level_of_a_raised_span():
    text = "Please pay nine hundred rupees before the end of this month."
    a, b = text.index("nine"), text.index(" before")
    flat, raised = render(text), render(text, pitch_spans=[[a, b, 4.0]])
    low = measure_span(flat.audio, flat.sr, flat.timing, a, b)
    high = measure_span(raised.audio, raised.sr, raised.timing, a, b)
    assert 12 * np.log2(high.f0_median_hz / low.f0_median_hz) == pytest.approx(4.0, abs=0.3)

    truth = flat.f0[int(low.start_s * flat.sr) : int(low.end_s * flat.sr)]
    assert low.f0_median_hz == pytest.approx(np.median(truth), rel=0.03)

    louder = flat.audio.copy()
    louder[int(low.start_s * flat.sr) : int(low.end_s * flat.sr)] *= 2
    up = measure_span(louder, flat.sr, flat.timing, a, b)
    whole = measure_span(louder, flat.sr, flat.timing, 0, len(text))
    assert whole.level_db_rel == pytest.approx(0.0, abs=0.2)
    rest = measure_span(louder, flat.sr, flat.timing, b + 1, len(text))
    before = low.level_db_rel - measure_span(flat.audio, flat.sr, flat.timing, b + 1, len(text)).level_db_rel
    assert up.level_db_rel - rest.level_db_rel - before == pytest.approx(6.02, abs=0.2)


def test_words_without_syllables_give_no_rate():
    text = "Send four hundred rupees today."
    r = render(text)
    bare = Timing(words=r.timing.words, source="words only")
    m = measure_span(r.audio, r.sr, bare, 5, 17)
    assert m.rate_syl_s is None and m.n_syllables is None
    assert any("no syllables" in n for n in m.notes)
    assert m.duration_s > 0 and m.f0_median_hz and m.level_db_rel is not None


def test_a_loose_word_edge_does_not_hide_the_pause():
    """An aligner often gives the silence to a neighbour, or misses the edge by a few frames."""
    text = "The total is, six hundred rupees, for two people."
    r = render(text)
    exact = span(r, text, "six hundred rupees")
    for shift in (-0.03, 0.03):
        words = [
            w.model_copy(update={"start": w.start + shift, "end": w.end + shift}) for w in r.timing.words
        ]
        a, b = text.index("six"), text.index(", for")
        m = measure_span(r.audio, r.sr, Timing(words=words, source="shifted"), a, b)
        assert m.pause_before_s == exact.pause_before_s > 0.15
        assert m.pause_after_s == exact.pause_after_s > 0.15
        assert m.inner_pauses_s == ()

    first = text.index("six")
    pause = max(p for p in r.pauses if p[1] <= exact.start_s + 1e-6)
    words = [w.model_copy(update={"start": pause[0]}) if w.char_start == first else w for w in r.timing.words]
    swallowed = Timing(words=words, syllables=r.timing.syllables, source="swallowed")
    m = measure_span(r.audio, r.sr, swallowed, first, text.index(", for"))
    assert m.pause_before_s == exact.pause_before_s and m.inner_pauses_s == ()
    assert m.rate_syl_s == pytest.approx(exact.rate_syl_s, rel=0.05)


def test_a_pause_near_a_misplaced_edge_is_unknown_not_absent():
    text = "The total is, six hundred rupees, for two people."
    r = render(text)
    a, b = text.index("six"), text.index(", for")
    exact = measure_span(r.audio, r.sr, r.timing, a, b)
    for shift in (-0.16, -0.08, 0.08, 0.16):
        words = [
            w.model_copy(update={"start": w.start + shift, "end": w.end + shift}) for w in r.timing.words
        ]
        m = measure_span(r.audio, r.sr, Timing(words=words, source="shifted"), a, b)
        # One edge still lands in its pause; the other lands inside a word, away from its pause.
        seen, lost = ("before", "after") if shift < 0 else ("after", "before")
        assert getattr(m, f"pause_{seen}_s") == getattr(exact, f"pause_{seen}_s") > 0.15
        assert getattr(m, f"pause_{lost}_s") is None
        assert any(f"pause {lost} is unknown" in n for n in m.notes)

    plain = "Your table is booked for seven thirty in the evening."
    r = render(plain)
    a = plain.index("seven")
    words = [w.model_copy(update={"start": w.start + 0.1, "end": w.end + 0.1}) for w in r.timing.words]
    shifted = Timing(words=words, syllables=r.timing.syllables, source="shifted")
    m = measure_span(r.audio, r.sr, shifted, a, a + 12)
    assert (m.pause_before_s, m.pause_after_s, m.notes) == (0.0, 0.0, ())  # there is none anywhere near


@pytest.mark.parametrize("noise", ["white", "babble"])
def test_noise_hides_pauses_and_says_so(noise):
    text = "The total is, six hundred rupees, for two people."
    r = render(text)
    a, b = text.index("six"), text.index(", for")
    exact = measure_span(r.audio, r.sr, r.timing, a, b)
    hum = make_noise(noise, len(r.audio), r.sr, 1)
    level = active_level_dbfs(r.audio, r.sr)

    def at(snr, *where):
        noisy = r.audio + hum * 10 ** ((level - snr) / 20)
        return measure_span(noisy, r.sr, r.timing, *where)

    fair = at(30, a, b)
    assert fair.pause_before_s == pytest.approx(exact.pause_before_s, abs=0.02)
    assert fair.pause_after_s == pytest.approx(exact.pause_after_s, abs=0.02) and fair.notes == ()
    for snr in (16, 10, 0):
        m = at(snr, a, b)
        assert m.pause_before_s is None and m.pause_after_s is None and m.inner_pauses_s == ()
        assert any("noise" in n for n in m.notes)
    whole = at(10, 0, len(text))  # nothing comes before the text or after it
    assert (whole.pause_before_s, whole.pause_after_s) == (0.0, 0.0)


def test_part_of_a_word():
    # One word: "ka" 0.2-0.4, "ma" 0.4-0.6, "la" 0.6-0.8
    sr = 16000
    t = np.arange(sr) / sr
    x = np.where((t > 0.2) & (t < 0.8), 0.3 * np.sin(2 * np.pi * 150 * t), 0.0)
    syllables = [
        SyllableSpan(akshara=a, word_index=0, start=s, end=s + 0.2, nucleus_start=s, nucleus_end=s + 0.2)
        for a, s in (("ka", 0.2), ("ma", 0.4), ("la", 0.6))
    ]
    word = WordSpan(text="kamala", char_start=0, char_end=6, start=0.2, end=0.8)
    m = measure_span(x, sr, Timing(words=[word], syllables=syllables, source="hand"), 2, 4)
    assert (m.start_s, m.end_s, m.n_syllables, m.notes) == (0.4, pytest.approx(0.6), 1, ())
    m = measure_span(x, sr, Timing(words=[word], source="hand"), 2, 4)
    assert (m.start_s, m.end_s) == (0.2, 0.8)
    assert any("part of word 0" in n for n in m.notes)


def test_the_minimum_pause():
    sr = 16000
    t = np.arange(int(1.2 * sr)) / sr
    word = WordSpan(text="aa", char_start=0, char_end=2, start=0.1, end=1.1)
    for gap, found in ((SPAN_MIN_PAUSE_S - 0.03, 0), (SPAN_MIN_PAUSE_S + 0.03, 1)):
        x = 0.3 * np.sin(2 * np.pi * 150 * t) * ((t > 0.1) & (t < 1.1) & ~((t > 0.5) & (t < 0.5 + gap)))
        m = measure_span(x, sr, Timing(words=[word], source="hand"), 0, 2)
        assert len(m.inner_pauses_s) == found


def test_silence_and_bad_spans():
    word = WordSpan(text="aa", char_start=0, char_end=2, start=0.1, end=0.5)
    timing = Timing(words=[word], source="hand")
    m = measure_span(np.zeros(16000), 16000, timing, 0, 2)
    assert m.level_db_rel is None and m.f0_median_hz is None and len(m.notes) == 3
    with pytest.raises(ValueError, match="no timed word"):
        measure_span(np.zeros(16000), 16000, timing, 5, 9)
    with pytest.raises(ValueError, match="empty span"):
        measure_span(np.zeros(16000), 16000, timing, 1, 1)
