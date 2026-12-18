"""Every number here is measured from the output audio against the synthetic provider's exact timing."""

import numpy as np
import pytest

from voice_ai.analysis.measures import f0_track, find_pauses
from voice_ai.contracts import SynthRequest, Timing
from voice_ai.providers.synthetic import SyntheticProvider
from voice_ai.quality.accuracy import pause_accuracy, pitch_shift_accuracy
from voice_ai.quality.clicks import detect_clicks
from voice_ai.quality.loudness import check_loudness, check_peak
from voice_ai.warp import get_backend, parse
from voice_ai.warp.apply import CUT_TRIM_S, WarpConfig, apply_markup

TEXT = "आज मौसम बहुत अच्छा है, हम बाज़ार जाएंगे।"


@pytest.fixture(params=["world", "psola"])
def backend(request):
    return get_backend(request.param)


def synth(text):
    r = SyntheticProvider().render(SynthRequest(provider="synthetic", model="synthetic-v1", text=text))
    return r.audio, r.sr, r.timing


def warp(markup, backend, **config):
    doc = parse(markup)
    audio, sr, timing = synth(doc.plain_text)
    res = apply_markup(audio, sr, timing, doc, WarpConfig(**config), backend)
    assert res.audio.dtype == np.float32 and np.isfinite(res.audio).all()
    assert check_loudness(res.audio, sr).passed and check_peak(res.audio, sr).passed
    clicks = detect_clicks(res.audio, sr, res.joins)
    assert clicks.passed, clicks
    return audio, timing, res


def shift_st(audio, timing, res, spans, new_spans=None):
    """Median F0 change over matching stretches of source and output."""
    t0, f0 = f0_track(audio, res.sr)
    t1, f1 = f0_track(res.audio, res.sr)
    diffs = []
    for (a, b), (c, d) in zip(spans, new_spans or spans, strict=True):
        for u in np.linspace(0.1, 0.9, 25):
            x, y = np.argmin(abs(t0 - (a + u * (b - a)))), np.argmin(abs(t1 - (c + u * (d - c))))
            if f0[x] > 0 and f1[y] > 0:
                diffs.append(12 * np.log2(f1[y] / f0[x]))
    assert len(diffs) > 5
    return float(np.median(diffs))


def nuclei(timing, words):
    return [(s.nucleus_start, s.nucleus_end) for s in timing.syllables if s.word_index in words]


def pause_at(res, word):
    """Measured silence between `word` and the next one."""
    a, b = res.timing.words[word].end, res.timing.words[word + 1].start
    hit = [(e - s) for s, e in find_pauses(res.audio, res.sr, 0.05) if s < b + 0.02 and e > a - 0.02]
    assert len(hit) == 1
    return hit[0]


def test_no_tags_only_changes_level():
    audio, timing, res = warp(TEXT, None)
    gain = np.dot(res.audio, audio) / np.dot(audio, audio)
    assert len(res.audio) == len(audio) and not res.joins and not res.warnings
    assert np.corrcoef(res.audio, audio)[0, 1] > 0.99 and gain > 0
    assert res.timing.words == timing.words


@pytest.mark.parametrize("ms", [200, 600, 1500])
def test_pause_where_speech_is_continuous(ms):
    _, _, res = warp(f"आज मौसम [pause {ms}ms] बहुत अच्छा है।", None)
    check = pause_accuracy(ms / 1000, pause_at(res, 1))
    assert check.passed, check
    assert len(res.joins) == 2


@pytest.mark.parametrize("ms", [100, 600])
def test_pause_sets_the_total_where_the_source_already_pauses(ms):
    _, _, res = warp(f"आज मौसम अच्छा है, [pause {ms}ms] हम चलेंगे।", None)
    check = pause_accuracy(ms / 1000, pause_at(res, 3))
    assert check.passed, check


def test_several_pauses_and_warped_timing():
    _, timing, res = warp("आज [pause 300ms] मौसम [pause 500ms] बहुत [pause 400ms] अच्छा है।", None)
    for i, want in enumerate((0.3, 0.5, 0.4)):
        assert pause_accuracy(want, pause_at(res, i)).passed
        gap = res.timing.words[i + 1].start - res.timing.words[i].end
        assert gap == pytest.approx(want, abs=0.03)
    assert res.timing.words[-1].end == pytest.approx(
        timing.words[-1].end + 1.2 - 3 * 2 * CUT_TRIM_S, abs=0.005
    )


def test_pause_at_the_edges_is_added():
    audio, timing, res = warp("[pause 300ms] आज मौसम अच्छा है। [pause 400ms]", None)
    assert len(res.audio) / res.sr == pytest.approx(len(audio) / res.sr + 0.7, abs=0.001)
    assert res.timing.words[0].start == pytest.approx(timing.words[0].start + 0.3, abs=0.001)


def test_pause_inside_a_word_moves_to_its_edge():
    _, _, res = warp("आज मौ[pause 600ms]सम अच्छा है।", None)
    assert pause_accuracy(0.6, pause_at(res, 1)).passed  # halfway through: goes after the word
    assert any("inside" in w for w in res.warnings)


@pytest.mark.parametrize("st", [3.0, -3.0, 1.0])
def test_pitch_span(backend, st):
    audio, timing, res = warp(f"आज {{pitch {st}st}}मौसम बहुत{{/pitch}} अच्छा है।", backend)
    check = pitch_shift_accuracy(st, shift_st(audio, timing, res, nuclei(timing, {1, 2})))
    assert check.passed, check
    assert abs(shift_st(audio, timing, res, nuclei(timing, {0, 3, 4}))) < 0.15
    assert len(res.audio) == len(audio)


@pytest.mark.parametrize("rate", [0.85, 1.25])
def test_rate_span(backend, rate):
    """The span sits between two source pauses, so the distance between them shows its true length."""
    audio, timing, res = warp(f"आज मौसम है, {{rate {rate}}}बहुत अच्छा बाज़ार{{/rate}}, हम चलेंगे।", backend)
    source = timing.words[5].end - timing.words[3].start
    (_, a), (b, _) = find_pauses(res.audio, res.sr)
    assert b - a == pytest.approx(source / rate, abs=0.03)
    assert a == pytest.approx(timing.words[3].start, abs=0.02)  # nothing before the span moved
    assert res.timing.words[5].end - res.timing.words[3].start == pytest.approx(source / rate, abs=0.002)
    words = {3, 4, 5}
    assert abs(shift_st(audio, timing, res, nuclei(timing, words), nuclei(res.timing, words))) < 0.25


def test_emphasis(backend):
    audio, timing, res = warp("आज मौसम, *बाज़ार*, अच्छा है।", backend)
    word, new = timing.words[2], res.timing.words[2]
    (_, a), (b, _) = find_pauses(res.audio, res.sr)
    assert b - a == pytest.approx(1.15 * word.duration, abs=0.03)

    syls = [(i, s) for i, s in enumerate(timing.syllables) if s.word_index == 2]
    i, peak = max(syls, key=lambda x: round(x[1].nucleus_end - x[1].nucleus_start, 3))
    moved = res.timing.syllables[i]

    def middle(s):
        mid, half = (s.nucleus_start + s.nucleus_end) / 2, 0.25 * (s.nucleus_end - s.nucleus_start)
        return [(mid - half, mid + half)]

    check = pitch_shift_accuracy(2.0, shift_st(audio, timing, res, middle(peak), middle(moved)))
    assert check.passed, check
    edges = [(word.start, word.start + 0.04)], [(new.start, new.start + 0.046)]
    assert shift_st(audio, timing, res, *edges) < 1.2  # a peak, not a flat lift

    def level(x, s):
        part = x[int(s.nucleus_start * res.sr) : int(s.nucleus_end * res.sr)]
        return 20 * np.log10(np.sqrt(np.mean(part**2)))

    plain = apply_markup(
        audio,
        res.sr,
        timing,
        parse("आज मौसम, *बाज़ार*, अच्छा है।"),
        WarpConfig(emphasis_db=0.0, target_lufs=None),
        backend,
    )
    lifted = apply_markup(
        audio, res.sr, timing, parse("आज मौसम, *बाज़ार*, अच्छा है।"), WarpConfig(target_lufs=None), backend
    )
    assert level(lifted.audio, moved) - level(plain.audio, moved) == pytest.approx(2.0, abs=0.3)


def test_phrase_break(backend):
    _, timing, res = warp("आज, मौसम बहुत // अच्छा है।", backend)
    assert pause_accuracy(0.25, pause_at(res, 2)).passed
    last = [s for s in timing.syllables if s.word_index == 2][-1]
    added = 0.3 * last.duration
    (_, a), (b, _) = find_pauses(res.audio, res.sr)
    assert b - a == pytest.approx(timing.words[2].end - timing.words[1].start + added, abs=0.03)


def test_explicit_pause_replaces_the_phrase_default():
    _, _, res = warp("आज मौसम // [pause 600ms] बहुत अच्छा है।", None)
    assert pause_accuracy(0.6, pause_at(res, 1)).passed


def test_overlapping_tags(backend):
    markup = "आज {rate 0.8}{pitch +3st}मौसम *बाज़ार*{/pitch} // बहुत{/rate} अच्छा है।"
    _, timing, res = warp(markup, backend)
    assert any("pitch shift of +5.0" in w for w in res.warnings)
    assert any("stretch of 1.87x" in w for w in res.warnings)  # 1.15 x 1.3 / 0.8
    assert pause_accuracy(0.25, pause_at(res, 2)).passed
    assert res.timing.words[1].duration == pytest.approx(timing.words[1].duration / 0.8, abs=0.002)


def test_tag_on_part_of_a_word_uses_syllables(backend):
    _, timing, res = warp("आज बा{rate 0.8}ज़ार{/rate} है।", backend)
    assert timing.words[1].duration < res.timing.words[1].duration < timing.words[1].duration / 0.8


def test_timing_without_syllables_still_works(backend):
    doc = parse("आज *मौसम* // अच्छा है।")
    audio, sr, timing = synth(doc.plain_text)
    res = apply_markup(audio, sr, timing.model_copy(update={"syllables": []}), doc, backend=backend)
    assert pause_accuracy(0.25, pause_at(res, 1)).passed
    assert any("no syllables" in w for w in res.warnings)


def test_mismatched_timing_and_untimed_tags_warn():
    doc = parse("आज {pitch +2st}मौसम{/pitch}")
    audio, sr, _ = synth("आज मौसम")
    res = apply_markup(audio, sr, Timing(source="none"), doc)
    assert any("covers no timed word" in w for w in res.warnings)


def test_phrase_break_is_clean_for_any_noise(monkeypatch):
    """PSOLA's unvoiced sound depends on its seed; a lucky seed must not be what keeps the join clean."""
    from voice_ai.warp import psola_backend

    for seed in range(1, 31):
        monkeypatch.setattr(psola_backend, "SEED", seed)
        warp("आज, मौसम बहुत // अच्छा है।", psola_backend.PsolaBackend())


def place_word(timing, index, at):
    """A word the aligner could not find: zero length, no syllables."""
    words = list(timing.words)
    words[index] = words[index].model_copy(update={"start": at, "end": at, "interpolated": True})
    syllables = [s for s in timing.syllables if s.word_index != index]
    return timing.model_copy(update={"words": words, "syllables": syllables})


@pytest.mark.parametrize(("first", "second"), [(80, 80), (500, 600)])
def test_two_pauses_in_one_source_silence(first, second):
    doc = parse(f"आज मौसम [pause {first}ms] बहुत, [pause {second}ms] अच्छा है।")
    audio, sr, timing = synth(doc.plain_text)
    before, after = timing.words[2].end, timing.words[3].start
    timing = place_word(timing, 2, (before + after) / 2)
    # Silence the real word 2 so that one long source silence holds both requests.
    # It fades, so the input itself has no click.
    t = np.arange(len(audio)) / sr
    start = timing.words[1].end
    keep = np.clip(np.maximum((start - t) / 0.01, (t - before) / 0.01), 0, 1)
    audio = (audio * (0.5 - 0.5 * np.cos(np.pi * keep))).astype(np.float32)
    res = apply_markup(audio, sr, timing, doc)
    (a, b), *rest = find_pauses(res.audio, sr)
    assert not rest and pause_accuracy((first + second) / 1000, b - a).passed
    assert detect_clicks(res.audio, sr, res.joins).passed
    assert Timing.model_validate_json(res.timing.model_dump_json()) == res.timing
    assert res.timing.words[2].start == pytest.approx(a + first / 1000, abs=0.03)
    assert res.joins == sorted(res.joins)


def test_timing_longer_than_the_audio_is_refused():
    doc = parse("आज मौसम बहुत *अच्छा* है।")
    audio, sr, timing = synth(doc.plain_text)
    with pytest.raises(ValueError, match="timing ends at"):
        apply_markup(audio[: len(audio) // 2], sr, timing, doc)


def test_timing_slightly_past_the_end_is_trimmed():
    doc = parse("आज {rate 0.9}मौसम{/rate}")
    audio, sr, timing = synth(doc.plain_text)
    n = round((timing.words[1].end - 0.03) * sr)
    res = apply_markup(audio[:n], sr, timing, doc)
    assert res.timing.words[1].end <= len(res.audio) / sr + 1e-6
    late = place_word(timing, 1, n / sr + 0.02)
    assert any("under 10 ms" in w for w in apply_markup(audio[:n], sr, late, doc).warnings)


def test_emphasis_on_an_empty_word_warns():
    doc = parse("आज *मौसम* बहुत अच्छा है।")
    audio, sr, timing = synth(doc.plain_text)
    res = apply_markup(audio, sr, place_word(timing, 1, timing.words[1].end), doc)
    assert any("emphasis" in w and "ignored" in w for w in res.warnings)


@pytest.mark.parametrize("markup", ["आज मौसम // बहुत अच्छा है।", "आज मौसम // बहुत *अच्छा* है।"])
def test_phrase_break_without_syllables_is_clean(backend, markup):
    doc = parse(markup)
    audio, sr, timing = synth(doc.plain_text)
    res = apply_markup(audio, sr, timing.model_copy(update={"syllables": []}), doc, backend=backend)
    clicks = detect_clicks(res.audio, sr, res.joins)
    assert clicks.passed, clicks
