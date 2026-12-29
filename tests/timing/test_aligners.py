from dataclasses import dataclass

import numpy as np
import pytest

from natspeak.audio import write_wav
from natspeak.contracts import Aligner, SynthRequest, Timing
from natspeak.providers.synthetic import SyntheticProvider
from natspeak.quality.accuracy import alignment_error
from natspeak.text.testset import load_testset
from natspeak.text.tokens import tokenize_words
from natspeak.timing.aligners import ElevenLabsCharAligner, SaarasSttAligner, get_aligner, map_words
from natspeak.timing.segmenter import word_units
from natspeak.timing.textgrid import read_textgrid, write_textgrid


@dataclass
class Heard:
    text: str
    start: float
    end: float


class FakeSTT:
    def __init__(self, words):
        self.words = words

    def transcribe(self, audio_path, language):
        return self.words


def synth(tmp_path, text, language="hi-IN", **params):
    req = SynthRequest(
        provider="synthetic", model="synthetic-v1", text=text, language=language, params=params
    )
    return SyntheticProvider(out_dir=tmp_path).synth(req)


def check_shape(timing, text):
    assert [(w.text, w.char_start, w.char_end) for w in timing.words] == tokenize_words(text)
    assert all(a.end <= b.start + 1e-9 for a, b in zip(timing.words, timing.words[1:], strict=False))
    for s in timing.syllables:
        w = timing.words[s.word_index]
        assert w.start - 1e-9 <= s.start <= s.nucleus_start <= s.nucleus_end <= s.end <= w.end + 1e-9
    Timing.model_validate(timing.model_dump())


@pytest.mark.parametrize("punctuated", [True, False])
def test_segmenter_word_boundaries(tmp_path, punctuated):
    """Target: median 20 ms or less, on sentences of both languages and all registers."""
    errors, languages = [], set()
    for item in load_testset()[::3]:
        text = item.punctuated if punctuated else item.unpunctuated
        res = synth(tmp_path, text, item.language)
        t = get_aligner("segmenter").align(res.audio_path, text, item.language)
        check_shape(t, text)
        assert t.audio_sha256 == res.provider_timing.audio_sha256
        errors.append(alignment_error(t, res.provider_timing))
        languages.add(item.language)
    assert len(errors) >= 15 and languages == {"hi-IN", "mr-IN"}
    assert np.median([e["median_ms"] for e in errors]) <= 20
    assert max(e["median_ms"] for e in errors) <= 20


def test_segmenter_number_token(tmp_path):
    text = "मुझे 25 किताबें चाहिए।"
    res = synth(tmp_path, text)
    t = get_aligner("segmenter").align(res.audio_path, text, "hi-IN")
    check_shape(t, text)
    assert sum(s.word_index == 1 for s in t.syllables) == 2
    assert alignment_error(t, res.provider_timing)["median_ms"] <= 20


def test_segmenter_flags_wrong_text_silence_and_short_audio(tmp_path):
    res = synth(tmp_path, "घर चलो।")
    long_text = "मैं कल सुबह अपने पुराने दोस्तों के साथ नदी के किनारे घूमने जाऊँगा"
    t = get_aligner("segmenter").align(res.audio_path, long_text, "hi-IN")
    check_shape(t, long_text)
    assert t.warnings
    path = tmp_path / "silence.wav"
    write_wav(path, np.zeros(24000, np.float32), 24000)
    t = get_aligner("segmenter").align(path, "घर चलो", "hi-IN")
    check_shape(t, "घर चलो")
    assert t.warnings and all(w.interpolated for w in t.words)
    assert get_aligner("segmenter").align(path, "।", "hi-IN").words == []


def test_saaras_maps_numbers_spelling_and_gaps(tmp_path):
    text = "हिंदी की 125 किताबें, बहुत सुंदर थीं।"
    res = synth(tmp_path, text)
    true = res.provider_timing.words
    n = true[2]
    third = (n.end - n.start) / 3
    heard = [Heard("हिन्दी", true[0].start, true[0].end), Heard("की", true[1].start, true[1].end)]
    heard += [
        Heard(w, n.start + k * third, n.start + (k + 1) * third) for k, w in enumerate(["एक", "सौ", "पच्चीस"])
    ]
    heard += [
        Heard("किताबे", true[3].start, true[3].end),
        Heard("अच्छा", true[4].start, true[4].end),
        Heard("सुंदर", true[5].start, true[5].end),
        Heard("थीं।", true[6].start, true[6].end),
    ]
    t = SaarasSttAligner(FakeSTT(heard)).align(res.audio_path, text, "hi-IN")
    check_shape(t, text)
    assert [w.interpolated for w in t.words] == [False, False, False, False, True, False, False]
    assert t.words[4].confidence < 0.5 < t.words[3].confidence
    assert t.words[2].start == pytest.approx(n.start) and t.words[2].end == pytest.approx(n.end)
    assert alignment_error(t, res.provider_timing)["median_ms"] < 1
    assert "1 of 7" in t.warnings[0]


def test_saaras_joined_split_and_extra_words(tmp_path):
    text = "धीरे-धीरे राम घर गया"
    res = synth(tmp_path, text)
    w = res.provider_timing.words
    heard = [
        Heard("धीरेधीरे", w[0].start, w[1].end),
        Heard("उम्म", w[1].end, w[2].start),
        Heard("राम", w[2].start, w[2].end),
        Heard("घर", w[3].start, w[3].end),
        Heard("ग", w[4].start, w[4].start + 0.1),
        Heard("या", w[4].start + 0.1, w[4].end),
    ]
    t = SaarasSttAligner(FakeSTT(heard)).align(res.audio_path, text, "hi-IN")
    check_shape(t, text)
    assert not any(x.interpolated for x in t.words)
    assert t.words[4].end == pytest.approx(w[4].end)


def test_saaras_nothing_heard(tmp_path):
    res = synth(tmp_path, "घर चलो।")
    t = SaarasSttAligner(FakeSTT([])).align(res.audio_path, "घर चलो।", "hi-IN")
    check_shape(t, "घर चलो।")
    assert all(x.interpolated for x in t.words) and t.warnings


def test_elevenlabs_keeps_provider_times(tmp_path):
    text = "नमस्ते, आज मौसम अच्छा है।"
    res = synth(tmp_path, text)
    t = ElevenLabsCharAligner(res.provider_timing).align(res.audio_path, text, "hi-IN")
    check_shape(t, text)
    assert alignment_error(t, res.provider_timing)["max_ms"] < 0.1
    nuclei = [
        abs(a.nucleus_start - b.nucleus_start)
        for a, b in zip(t.syllables, res.provider_timing.syllables, strict=True)
    ]
    assert np.median(nuclei) < 0.02
    with pytest.raises(ValueError, match="provider_timing"):
        get_aligner("elevenlabs").align(res.audio_path, text, "hi-IN")


def test_names():
    for name in ("segmenter", "saaras", "elevenlabs"):
        assert isinstance(get_aligner(name), Aligner) and get_aligner(name).name == name
    with pytest.raises(ValueError, match="unknown aligner"):
        get_aligner("nope")


def test_touching_times_leave_room_for_a_missed_word(tmp_path):
    text = "घर चलो अब"
    res = synth(tmp_path, text)
    w = res.provider_timing.words
    heard = [Heard("घर", w[0].start, w[0].end), Heard("अब", w[0].end, w[2].end)]
    t = SaarasSttAligner(FakeSTT(heard)).align(res.audio_path, text, "hi-IN")
    check_shape(t, text)
    assert t.words[1].interpolated and all(x.duration >= 0.03 - 1e-9 for x in t.words)
    write_textgrid(t, tmp_path / "a.TextGrid", res.duration_s)
    assert [x.text for x in read_textgrid(tmp_path / "a.TextGrid").words] == text.split()


def test_abbreviations_use_the_spoken_form(tmp_path):
    text = "आज डॉ. शर्मा 5 कि.मी. दूर गए"
    units = word_units(text, "hi-IN")
    assert [(u.text, u.char_start, u.char_end) for u in units] == tokenize_words(text)
    assert [u.spoken for u in units] == ["आज", "डॉक्टर", "शर्मा", "पाँच", "किलो", "मीटर", "दूर", "गए"]
    assert not any(u.pause_after for u in units[:-1])
    assert units[1].syllables == ["डॉ", "क्टर"]
    res = synth(tmp_path, text)
    spoken = "आज डॉक्टर शर्मा पाँच किलोमीटर दूर गए".split()
    heard = [Heard(x, 0.1 + 0.2 * i, 0.3 + 0.2 * i) for i, x in enumerate(spoken)]
    t = SaarasSttAligner(FakeSTT(heard)).align(res.audio_path, text, "hi-IN")
    check_shape(t, text)
    assert not any(x.interpolated for x in t.words)


def test_three_words_joined(tmp_path):
    text = "आज के लिए धन्यवाद"
    res = synth(tmp_path, text)
    w = res.provider_timing.words
    heard = [Heard("आजकेलिए", w[0].start, w[2].end), Heard("धन्यवाद", w[3].start, w[3].end)]
    t = SaarasSttAligner(FakeSTT(heard)).align(res.audio_path, text, "hi-IN")
    check_shape(t, text)
    assert not any(x.interpolated for x in t.words)


def test_bad_stt_times_are_ignored(tmp_path):
    text = "घर चलो अब"
    res = synth(tmp_path, text)
    w = res.provider_timing.words
    heard = [Heard("घर", 0.5, 0.2), Heard("चलो", w[1].start, w[1].end), Heard("अब", 99.0, 99.5)]
    t = SaarasSttAligner(FakeSTT(heard)).align(res.audio_path, text, "hi-IN")
    check_shape(t, text)
    assert [x.interpolated for x in t.words] == [True, False, True]
    assert "2 recognised words" in t.warnings[0]


def test_missing_twin_lowers_confidence(tmp_path):
    text = "राम राम बोला"
    res = synth(tmp_path, text)
    w = res.provider_timing.words
    heard = [Heard("राम", w[0].start, w[0].end), Heard("बोला", w[2].start, w[2].end)]
    t = SaarasSttAligner(FakeSTT(heard)).align(res.audio_path, text, "hi-IN")
    assert max(t.words[0].confidence, t.words[1].confidence) <= 0.4 < t.words[2].confidence


def test_close_vowel_before_voiced_consonant(tmp_path):
    """The consonant used to take over the end of a preceding /i/, moving the join 50-180 ms early."""
    joins = []
    for item in load_testset():
        res = synth(tmp_path, item.unpunctuated, item.language)
        t = get_aligner("segmenter").align(res.audio_path, item.unpunctuated, item.language)
        true = res.provider_timing.words
        joins += [abs(a.end - b.end) for a, b in zip(t.words[:-1], true[:-1], strict=True)]
    assert np.mean(np.array(joins) > 0.04) < 0.02


@pytest.mark.parametrize(
    "text,language,spoken",
    [
        ("वह 10:30 बजे आया", "hi-IN", "वह दस बजकर तीस मिनट आया"),
        ("वह 10:00 बजे आया", "hi-IN", "वह दस बजे आया"),
        ("तो 10:30 वाजता आला", "mr-IN", "तो दहा वाजून तीस मिनिटे आला"),
        ("उसने ₹50 करोड़ दिए", "hi-IN", "उसने पचास करोड़ रुपये दिए"),
    ],
)
def test_unit_words_keep_their_own_times(tmp_path, text, language, spoken):
    res = synth(tmp_path, text, language)
    true = res.provider_timing.words
    heard = [Heard(w.text, w.start, w.end) for w in true]
    t = SaarasSttAligner(FakeSTT(heard)).align(res.audio_path, text, language)
    check_shape(t, text)
    assert alignment_error(t, res.provider_timing)["max_ms"] < 1
    assert not any(w.interpolated for w in t.words) and not t.warnings
    # The recogniser may also write the numbers out in words.
    heard = [Heard(w, 0.1 + 0.2 * i, 0.3 + 0.2 * i) for i, w in enumerate(spoken.split())]
    t = SaarasSttAligner(FakeSTT(heard)).align(res.audio_path, text, language)
    check_shape(t, text)
    assert not any(w.interpolated for w in t.words)
    assert t.words[-1].start == pytest.approx(heard[-1].start)


def test_same_written_word_pairs_when_the_reading_differs(tmp_path):
    text = "वह 10:30 बजे आया"
    res = synth(tmp_path, text)
    heard = [Heard(w, 0.1 + 0.2 * i, 0.3 + 0.2 * i) for i, w in enumerate("वह साढ़े दस बजे आया".split())]
    t = SaarasSttAligner(FakeSTT(heard)).align(res.audio_path, text, "hi-IN")
    assert t.words[2].start == pytest.approx(heard[3].start)


def test_punctuation_in_heard_words_takes_no_time():
    text = "दाम ₹ 500 है डॉ. राव"
    heard = [("दाम", 0, 1), ("₹", 1, 2), ("500", 2, 3), ("है", 3, 4), ("डॉ.", 4, 5), ("राव।", 5, 6)]
    words, missing = map_words(word_units(text, "hi-IN"), heard, "hi-IN", 6.0)
    assert missing == 0
    assert [(w.start, w.end) for w in words] == [(0, 1), (1, 3), (3, 4), (4, 5), (5, 6)]
