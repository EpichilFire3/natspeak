import hashlib

import numpy as np
import pytest

from voice_ai.contracts import Provider, SynthRequest
from voice_ai.providers.registry import available, get_provider
from voice_ai.providers.synthetic import SR, SyntheticProvider, naive_syllables
from voice_ai.quality.clicks import detect_clicks

TEXT = "नमस्ते, आप कैसे हैं? मैं office जा रहा हूँ।"


def req(text=TEXT, **params):
    return SynthRequest(provider="synthetic", model="synthetic-v1", text=text, params=params)


@pytest.fixture
def prov(tmp_path):
    return SyntheticProvider(tmp_path)


def tracked_f0(audio):
    """F0 from Praat, independent of the generator: (times, hz), 0 = unvoiced."""
    import parselmouth

    p = parselmouth.Sound(audio.astype(np.float64), SR).to_pitch_ac(pitch_floor=70, pitch_ceiling=500)
    return p.xs(), p.selected_array["frequency"]


def rms_db(x):
    return 10 * np.log10(np.mean(x**2) + 1e-12)


def test_result_is_complete_and_deterministic(prov, tmp_path):
    r = prov.synth(req())
    assert r.status == "ok" and r.sample_rate == SR
    assert r.provider_timing.audio_sha256 == hashlib.sha256(r.audio_path.read_bytes()).hexdigest()
    again = SyntheticProvider(tmp_path / "b").synth(req())
    assert again.provider_timing == r.provider_timing
    assert again.audio_path.read_bytes() == r.audio_path.read_bytes()
    assert b"PEAK" not in r.audio_path.read_bytes()[:100]  # this chunk holds the time of writing
    a, b = prov.render(req()).audio, SyntheticProvider(seed=1).render(req()).audio
    assert len(a) != len(b) or not np.array_equal(a, b)


def test_offsets_index_the_text_and_punctuation_is_outside_words(prov):
    t = prov.render(req()).timing
    assert [w.text for w in t.words] == ["नमस्ते", "आप", "कैसे", "हैं", "मैं", "office", "जा", "रहा", "हूँ"]
    assert all(TEXT[w.char_start : w.char_end] == w.text for w in t.words)
    assert t.words[0].end < t.words[1].start and t.words[3].end < t.words[4].start
    for i, w in enumerate(t.words):
        mine = [s for s in t.syllables if s.word_index == i]
        assert (mine[0].start, mine[-1].end) == (w.start, w.end)
        assert all(s.start <= s.nucleus_start < s.nucleus_end <= s.end for s in mine)


def test_pauses_are_silent_and_longer_for_sentences(prov):
    r = prov.render(req())
    (a0, a1), (b0, b1) = r.pauses
    assert b1 - b0 > 1.5 * (a1 - a0)
    for a, b in r.pauses:
        assert rms_db(r.audio[round(a * SR) : round(b * SR)]) < -75
    for w in r.timing.words:
        assert rms_db(r.audio[round(w.start * SR) : round(w.end * SR)]) > -35


def test_peak_and_no_clicks(prov):
    r = prov.render(req())
    assert np.abs(r.audio).max() == pytest.approx(0.501, abs=0.01)
    syls = r.timing.syllables
    joins = [x for s in syls for x in (s.start, s.nucleus_start, s.nucleus_end, s.end)]
    check = detect_clicks(r.audio, SR, joins)
    assert check.passed, check


def test_tracker_agrees_with_the_true_f0(prov):
    r = prov.render(req())
    times, hz = tracked_f0(r.audio)
    inside = np.zeros(len(times), bool)
    for s in r.timing.syllables:
        inside |= (times > s.nucleus_start + 0.02) & (times < s.nucleus_end - 0.02)
    voiced = inside & (hz > 0)
    assert voiced.sum() / inside.sum() > 0.95
    err = 12 * np.log2(hz[voiced] / r.f0[(times[voiced] * SR).astype(int)])
    assert np.median(np.abs(err)) < 0.1 and np.percentile(np.abs(err), 95) < 0.5


@pytest.mark.parametrize("st", [-4, 3])
def test_pitch_moves_f0_but_not_formants_or_timing(prov, st):
    base, up = prov.render(req()), prov.render(req(pitch=st))
    assert up.timing == base.timing
    _, h0 = tracked_f0(base.audio)
    _, h1 = tracked_f0(up.audio)
    assert 12 * np.log2(np.median(h1[h1 > 0]) / np.median(h0[h0 > 0])) == pytest.approx(st, abs=0.3)

    import parselmouth

    s = next(s for s in base.timing.syllables if s.akshara.startswith("जा"))
    f1 = [
        parselmouth.Sound(x.audio.astype(np.float64), SR).to_formant_burg(maximum_formant=5000)
        .get_value_at_time(1, (s.nucleus_start + s.nucleus_end) / 2) for x in (base, up)
    ]
    assert f1[1] == pytest.approx(f1[0], rel=0.12)


def test_pitch_span_shifts_only_its_words(prov):
    cs = TEXT.index("मैं")
    base, up = prov.render(req()), prov.render(req(pitch_spans=[[cs, cs + 3, 4]]))
    for i, w in enumerate(base.timing.words):
        mid = round((w.start + w.end) / 2 * SR)
        assert 12 * np.log2(up.f0[mid] / base.f0[mid]) == pytest.approx(4 if i == 4 else 0, abs=1e-6)


def test_pace_scales_timing_and_loudness_is_ignored(prov):
    base, fast = prov.render(req()), prov.render(req(pace=2.0))
    assert len(fast.audio) / len(base.audio) == pytest.approx(0.5, abs=0.01)
    assert np.array_equal(base.audio, prov.render(req(loudness=3)).audio)


def test_question_ends_higher(prov):
    q, s = prov.render(req("आप आ रहे हैं?")), prov.render(req("आप आ रहे हैं।"))
    end = round(q.timing.words[-1].end * SR) - 1
    assert 12 * np.log2(q.f0[end] / s.f0[end]) > 5


@pytest.mark.parametrize(
    "params",
    [{"pace": 0}, {"pitch": "high"}, {"pitch_spans": [[1]]},
     {"pitch_spans": 5}, {"pitch_spans": "abc"}, {"pitch_spans": [[0, 6, float("nan")]]},
     {"pitch_spans": [[0, 6, float("inf")]]}, {"pitch_spans": [[0, 6, 25]]}],
)
def test_bad_params_are_rejected(prov, params):
    r = prov.synth(req(**params))
    assert r.status == "rejected" and r.error_code == 400


def test_text_without_words_is_rejected(prov):
    assert prov.synth(req("।?!")).status == "rejected"


def test_naive_syllables_join_back():
    for w in ("नमस्ते", "क्या", "लड़का", "office", "strength", "हूँ", "123"):
        assert "".join(naive_syllables(w)) == w


def test_registry():
    assert "synthetic" in available()
    for name in ("synthetic", "mock", "local_espeak", "sarvam", "elevenlabs", "google_chirp", "local"):
        assert isinstance(get_provider(name), Provider)
    with pytest.raises(ValueError, match="unknown provider"):
        get_provider("nope")
