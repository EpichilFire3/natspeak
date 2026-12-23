import importlib.util
import subprocess
import sys

import numpy as np
import pytest

from voice_ai.audio import write_wav
from voice_ai.contracts import Aligner, Timing
from voice_ai.text.tokens import tokenize_words
from voice_ai.timing import neural
from voice_ai.timing.aligners import get_aligner
from voice_ai.timing.neural import FRAME_S, LABELS, Letter
from voice_ai.timing.segmenter import extract_features, word_units


def needs_extra(test):
    skip = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is not installed")
    return pytest.mark.neural(skip(test))


# Romanisation runs no model, so it needs uroman and not torch.
needs_uroman = pytest.mark.skipif(
    importlib.util.find_spec("uroman") is None, reason="uroman is not installed"
)


def test_import_does_not_load_torch():
    code = "import sys, voice_ai.timing.neural; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_get_aligner_builds_it_without_the_model():
    aligner = get_aligner("mms")
    assert isinstance(aligner, Aligner) and aligner.name == neural.SOURCE == "mms-fa"
    with pytest.raises(ValueError):
        get_aligner("mms", snap="sideways")


# --- romanisation ----------------------------------------------------------------------------------


def romanised(text, language):
    units = word_units(text, language)
    letters = neural.romanise(units, language)
    words = ["".join(x.char for x in letters if x.word == i) for i in range(len(units))]
    syllables = [[x.syllable for x in letters if x.word == i] for i in range(len(units))]
    return units, words, syllables


def check_letters(units, words, syllables):
    """Every letter is one the model knows, and syllables are numbered in order, none left out."""
    for unit, word, ids in zip(units, words, syllables, strict=True):
        assert set(word) <= set(LABELS[1:])
        assert ids == sorted(ids) and set(ids) == set(range(len(unit.syllables)))


@needs_uroman
def test_hindi_number_hinglish_conjunct_nukta_and_repeats():
    text = "25 Booking पक्का ज़रूरत है है"
    units, words, syllables = romanised(text, "hi-IN")
    check_letters(units, words, syllables)
    assert [(u.text, u.char_start, u.char_end) for u in units] == tokenize_words(text)
    assert words == ["pacciis", "booking", "pakkaa", "zaruurat", "hai", "hai"]  # 25 is heard as पच्चीस
    assert syllables[0] == [0, 0, 1, 1, 1, 1, 1]  # प | च्चीस
    assert syllables[2] == [0, 0, 1, 1, 1, 1]  # प | क्का


@needs_uroman
def test_gujarati_words_and_number():
    units, words, syllables = romanised("મારું બિલ ૨૫ રૂપિયા", "gu-IN")
    check_letters(units, words, syllables)
    assert words == ["maarum", "bil", "pacciis", "ruupiyaa"]


@needs_uroman
def test_spelled_abbreviation_is_heard_as_letter_names():
    units, words, syllables = romanised("OTP", "en-IN")
    check_letters(units, words, syllables)
    assert words == ["otipi"] and syllables == [[0, 1, 1, 2, 2]]


@needs_uroman
@pytest.mark.parametrize(("text", "language", "said"), [
    ("17th March", "en-IN", ["seventeen", "th", "march"]),
    ("1st 2nd 3rd", "en-IN", ["fir", "st", "seco", "nd", "thi", "rd"]),
    ("12th 21st 30th", "en-IN", ["twelf", "th", "twentyfir", "st", "thirtie", "th"]),
    ("1,000th", "en-IN", ["onethousand", "th"]),
    ("17th मार्च", "hi-IN", ["seventeen", "th", "maarca"]),
    ("17th", "mr-IN", ["seventeen", "th"]),
    ("17 th", "en-IN", ["seventeen", "th"]),
])  # fmt: skip
def test_ordinal_digits_are_heard_as_words(text, language, said):
    units, words, syllables = romanised(text, language)
    assert words == said
    check_letters(units, words, syllables)


@needs_uroman
def test_word_with_nothing_to_romanise_has_no_letters():
    _, words, _ = romanised("नमस्ते ॰ जी", "hi-IN")
    assert words == ["namaste", "", "jii"]


# --- alignment on a made-up emission matrix -----------------------------------------------------------


def emissions(n_frames, runs):
    """Log-probabilities that favour blank, except for (first, last + 1, letter) runs."""
    p = np.full((n_frames, len(LABELS)), 0.001)
    p[:, 0] = 0.9
    for a, b, c in runs:
        p[a:b, 0] = 0.001
        p[a:b, LABELS.index(c)] = 0.9
    return np.log(p / p.sum(1, keepdims=True))


def test_ctc_align_recovers_spans_including_a_doubled_letter():
    runs = [(2, 4, "k"), (5, 6, "a"), (8, 9, "a"), (9, 12, "l")]
    spans = neural.ctc_align(emissions(15, runs), [LABELS.index(c) for _, _, c in runs])
    assert [(a, b) for a, b, _ in spans] == [(a, b) for a, b, _ in runs]
    assert all(score > -0.2 for *_, score in spans)


def test_ctc_align_needs_enough_frames():
    with pytest.raises(ValueError, match="too short"):
        neural.ctc_align(emissions(2, []), [1, 1])
    assert neural.ctc_align(emissions(2, []), []) == []


def tone(sr, spans, duration):
    """A buzz inside each (start, end) span, silence elsewhere."""
    t = np.arange(int(sr * duration)) / sr
    x = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) * 0.2
    gate = np.zeros_like(t)
    for a, b in spans:
        gate[(t >= a) & (t < b)] = 1
    return (x * gate + 1e-5 * np.random.default_rng(0).standard_normal(t.size)).astype(np.float32)


def test_refine_lengthens_a_word_up_to_the_silence_after_it():
    feats = extract_features(tone(16000, [(0.2, 0.6), (1.0, 1.4)], 1.6), 16000)
    out = neural.refine([(0.21, 0.52), (1.02, 1.39)], feats)
    assert out[0] == pytest.approx((0.21, 0.6), abs=0.02)
    assert out[1] == pytest.approx((1.02, 1.4), abs=0.02)
    assert neural.refine([(0.21, 0.52)], feats, join=False) == [(0.21, 0.52)]


def test_refine_joins_two_words_with_no_silence_between():
    feats = extract_features(tone(16000, [(0.2, 1.0)], 1.2), 16000)
    out = neural.refine([(0.2, 0.55), (0.63, 1.0)], feats)
    assert out[0][1] == out[1][0] and 0.55 <= out[0][1] <= 0.63


def test_refine_snaps_to_sound_edges_only_when_asked():
    feats = extract_features(tone(16000, [(0.2, 0.6)], 0.8), 16000)
    for mode in ("energy", "voicing"):
        (got,) = neural.refine([(0.23, 0.57)], feats, join=False, snap=mode)
        assert got == pytest.approx((0.2, 0.6), abs=0.02)
    assert neural.refine([None, (0.23, 0.57)], feats, join=False) == [None, (0.23, 0.57)]


def test_build_timing_maps_letters_back_to_words_and_syllables():
    text = "काका ॰ का"
    units = word_units(text, "hi-IN")
    assert [u.syllables for u in units] == [["का", "का"], ["॰"], ["का"]]
    letters = [Letter("k", 0, 0), Letter("a", 0, 0), Letter("k", 0, 1), Letter("a", 0, 1)]
    letters += [Letter("k", 2, 0), Letter("a", 2, 0)]
    starts = [10, 13, 20, 23, 50, 53]  # frames of 20 ms
    log_probs = emissions(75, [(s, s + 2, x.char) for s, x in zip(starts, letters, strict=True)])
    feats = extract_features(tone(16000, [(0.2, 0.6), (1.0, 1.2)], 1.5), 16000)

    timing = neural.build_timing(log_probs, units, letters, feats)
    Timing.model_validate(timing.model_dump())
    assert [(w.text, w.char_start, w.char_end) for w in timing.words] == tokenize_words(text)
    first, nothing, last = timing.words
    assert first.start == pytest.approx(10 * FRAME_S)
    # Not lengthened to the silence: the sound up to it may belong to the word with no evidence.
    assert first.end == pytest.approx(25 * FRAME_S)
    assert last.start == pytest.approx(50 * FRAME_S) and last.end == pytest.approx(1.2, abs=0.02)
    assert nothing.interpolated and first.end <= nothing.start < nothing.end <= last.start
    assert first.confidence > 0.8 and nothing.confidence < first.confidence
    assert any("word 1" in w and "interpolated" in w for w in timing.warnings)
    assert [s.word_index for s in timing.syllables] == [0, 0, 1, 2]
    assert timing.syllables[1].start == pytest.approx(20 * FRAME_S)  # where its first letter starts
    for s in timing.syllables:
        w = timing.words[s.word_index]
        assert w.start - 1e-9 <= s.start <= s.nucleus_start <= s.nucleus_end <= s.end <= w.end + 1e-9


def test_build_timing_warns_about_a_word_placed_on_silence():
    units = word_units("का", "hi-IN")
    letters = [Letter("k", 0, 0), Letter("a", 0, 0)]
    feats = extract_features(tone(16000, [(1.0, 1.4)], 1.5), 16000)
    timing = neural.build_timing(emissions(75, [(5, 7, "k"), (8, 10, "a")]), units, letters, feats)
    assert any("no voiced sound" in w for w in timing.warnings)


def test_prior_syllables_needs_a_letter_for_every_syllable():
    (unit,) = word_units("काका", "hi-IN")
    feats = extract_features(tone(16000, [(0.0, 0.5)], 0.5), 16000)
    word = neural.WordSpan(text="काका", char_start=0, char_end=4, start=0.0, end=0.5)
    assert neural.prior_syllables(feats, unit, 0, word, [(Letter("k", 0, 0), 0.0, 0.02)]) is None


# --- the real model --------------------------------------------------------------------------------


@needs_extra
@pytest.mark.parametrize(
    "text,language",
    [("आपका बिल 25 रुपये है", "hi-IN"), ("તમારું બિલ તૈયાર છે", "gu-IN"), ("Your bill is ready", "en-IN")],
)
def test_model_gives_a_valid_timing(tmp_path, text, language):
    wav = tmp_path / "noise.wav"  # no speech: only the shape of the answer is checked here
    write_wav(wav, tone(24000, [(0.3, 2.7)], 3.0), 24000)
    timing = get_aligner("mms").align(wav, text, language)
    assert [(w.text, w.char_start, w.char_end) for w in timing.words] == tokenize_words(text)
    assert timing.source == "mms-fa" and timing.audio_sha256
    assert all(a.end <= b.start + 1e-9 for a, b in zip(timing.words, timing.words[1:], strict=False))
    assert {s.word_index for s in timing.syllables} == set(range(len(timing.words)))


@needs_extra
def test_model_labels_match_and_long_audio_keeps_its_frames():
    from torchaudio.pipelines import MMS_FA

    assert "".join(sorted(MMS_FA.get_dict(star=None), key=MMS_FA.get_dict(star=None).get)) == LABELS
    seconds = neural.CHUNK_S + 4
    frames = neural.emissions(np.zeros(int(16000 * seconds), np.float32), 16000)
    assert abs(len(frames) - seconds / FRAME_S) <= 2
