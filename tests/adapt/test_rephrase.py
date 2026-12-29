"""A recogniser miss is answered by other words, a failed gate by the delivery; and the fixes around them.

Offline: the synthetic voice, and recognisers that are stand-ins. Nothing here says anything about a
recogniser's or a listener's behaviour.
"""

from __future__ import annotations

import json
import re
from functools import partial

import numpy as np
import pytest

from natspeak.adapt import checks, loop, targets
from natspeak.adapt.capabilities import load_capabilities
from natspeak.adapt.models import (
    Attempt,
    Check,
    CheckTier,
    Level,
    Lever,
    ListenerContext,
    Need,
    Scorecard,
    SpanScore,
    StopReason,
    Trace,
)
from natspeak.adapt.policy import make_plan, next_plan, out_of_alternatives
from natspeak.adapt.realise import realise
from natspeak.adapt.targets import target_for
from natspeak.audio import read_wav, write_wav
from natspeak.bench import data
from natspeak.cache.store import CacheStore, cached_synth
from natspeak.contracts import CriticalSpan, SynthRequest, SynthStatus, Utterance
from natspeak.providers.synthetic import SyntheticProvider
from natspeak.stt.mock import MockTranscriber
from natspeak.text.normalize import normalize

# The cases of this file are style v1, which the stored benchmark runs were made in.
make_plan, next_plan = partial(make_plan, style="v1"), partial(next_plan, style="v1")
normalize, adapt = partial(normalize, style="v1"), partial(loop.adapt, style="v1")
LANGS = data.LANGUAGES
SARVAM = ("sarvam", "bulbul:v3")


@pytest.fixture(scope="module")
def caps():
    return load_capabilities()


def _marked(language, text, *spans):
    marked, pos = [], 0
    for kind, surface, value in spans:
        a = text.index(surface, pos)
        pos = a + len(surface)
        marked.append(CriticalSpan(kind=kind, char_start=a, char_end=pos, value=value))
    return Utterance(id="r1", language=language, text=text, spans=marked)


U = _marked("hi-IN", "आपका कोड 427913 है, समय शाम 6:30 बजे।", ("code", "427913", "427913"),
            ("time", "6:30", "18:30"))  # fmt: skip


def _tried(history, plan, utterance, missed=(), gate: str | None = None):
    spans = [SpanScore(span_index=i, kind=s.kind, correct=None if gate else i not in missed)
             for i, s in enumerate(utterance.spans)]  # fmt: skip
    found = []
    if gate:
        found = [Check(name=gate, passed=False, tier=CheckTier.timing, span_index=0, gate=False)]
        found[0] = found[0].model_copy(update={"gate": True})
    card = Scorecard.model_construct(
        checks=found, spans=spans, duration_s=1.0, length_ratio=1.0, recogniser=None if gate else "mock"
    )
    attempt = Attempt(index=len(history), plan=plan, audio_path="a.wav", duration_s=60.0)  # long: no cap
    return attempt.model_copy(update={"scorecard": card})


def _others(plan, utterance, missed):
    """Everything of a plan that a rephrase of `missed` must leave alone."""
    said = [plan.text[s.char_start : s.char_end] for s in plan.spans if s.span_index not in missed]
    levers = [u for u in plan.levers if u.lever not in (Lever.rephrase, Lever.grouping, Lever.punctuation)]
    return said, levers, plan.level, sorted(plan.params)


def test_a_miss_changes_the_missed_value_s_words_and_nothing_else(caps):
    context, history = ListenerContext(), []
    for missed in ((0, 1), (1,)):  # level 0, then level 1
        plan = next_plan(U, context, history, caps, *SARVAM)
        history.append(_tried(history, plan, U, missed))
    again = next_plan(U, context, history, caps, *SARVAM)
    before = history[-1].plan
    assert again.level is before.level is Level.text
    assert [s.form for s in again.spans] == [0, 1]
    assert _others(again, U, {1}) == _others(before, U, {1})
    assert "साढ़े छह बजे" in again.text and "छह बजकर तीस मिनट" in before.text
    assert again.text.replace("साढ़े छह बजे", "छह बजकर तीस मिनट") == before.text
    assert {u.span_index for u in again.levers if u.lever is Lever.rephrase} == {1}


@pytest.mark.parametrize("language", LANGS)
def test_rephrasing_a_stitched_plan_keeps_its_delivery(language, caps):
    for u in data.load(language):
        history = []
        for level in (Level.default, Level.native):
            history.append(_tried(history, make_plan(u, ListenerContext(), level, caps, *SARVAM), u, {0}))
        again = next_plan(u, ListenerContext(), history, caps, *SARVAM)
        before = history[-1].plan
        if again is None:  # nothing else to say: a name or an address
            assert out_of_alternatives(history), u.id
            continue
        assert again.level is Level.native and again.params == before.params, u.id
        assert [s.form for s in again.spans] == [1] + [0] * (len(u.spans) - 1), u.id
        assert _others(again, u, {0})[:2] == _others(before, u, {0})[:2], u.id


def test_the_forms_run_out(caps):
    name = _marked("hi-IN", "नमस्ते रमा जी।", ("name", "रमा", "रमा"))
    history = [_tried([], make_plan(name, ListenerContext(), 0, caps, *SARVAM), name, {0})]
    history.append(_tried(history, next_plan(name, ListenerContext(), history, caps, *SARVAM), name, {0}))
    assert next_plan(name, ListenerContext(), history, caps, *SARVAM) is None
    assert out_of_alternatives(history) and not out_of_alternatives(history, "slow")


def test_a_failed_gate_moves_the_delivery_and_not_the_words(caps):
    history = []
    for _ in range(2):
        plan = next_plan(U, ListenerContext(), history, caps, "synthetic", "synthetic-v1")
        history.append(_tried(history, plan, U, gate="pause_before"))
    after = next_plan(U, ListenerContext(), history, caps, "synthetic", "synthetic-v1")
    assert after.level is Level.native and [s.form for s in after.spans] == [0, 0]
    used = [x for x in after.levers if x.lever is Lever.stitch_span]
    assert [(x.span_index, x.value) for x in used] == [(0, None)]  # the pause asked for, no slowing
    assert not any(x.lever is Lever.say_twice for x in after.levers)


class Deaf:
    name, simulated = "deaf", True

    def transcribe(self, audio_path, language):
        return MockTranscriber("कुछ नहीं").transcribe(audio_path, language)


@pytest.mark.parametrize("setting", ["rephrase", "slow"])
def test_the_loop_records_which_reflex_it_used(tmp_path, caps, setting):
    name = _marked("hi-IN", "नमस्ते रमा जी।", ("name", "रमा", "रमा"))
    result = adapt(name, ListenerContext(channel="wideband", max_length_ratio=9), provider="synthetic",
                        model="synthetic-v1", caps=caps, recogniser=Deaf(), out_dir=tmp_path,
                        on_readback_miss=setting)  # fmt: skip
    trace = result.trace
    assert trace.on_readback_miss == setting
    assert Trace.model_validate_json(trace.model_dump_json()) == trace
    if setting == "rephrase":
        assert trace.stop_reason is StopReason.no_more_alternatives
        assert [a.plan.level for a in trace.attempts] == [0, 1]
    else:
        assert trace.stop_reason is not StopReason.no_more_alternatives and len(trace.attempts) > 2


def test_the_setting_comes_from_the_config():
    assert targets.config()["planning"]["on_readback_miss"] == "rephrase"


# --- what level 1 sends inside a critical span ------------------------------------------------------

TRIGGERS = {
    "digits beside AM/PM": r"\d\s*[AaPp]\.?\s?[Mm]\b",
    "a slash or dash date": r"\d{1,4}[/-]\d{1,2}[/-]\d{1,4}",
    "a rupee sign or Rs": r"₹|\bRs\b|\bINR\b",
    "decimal paise": r"\d\.\d",
    "a long unbroken digit string": r"\d{5,}",
    "letters against digits": r"[A-Za-z]\d|\d[A-Za-z]",
}


@pytest.mark.parametrize("language", LANGS)
def test_no_level_1_plan_sends_a_known_trigger_inside_a_span(language, caps):
    bad = []
    for u in data.load(language):
        for repeat in (0, 2):
            context = ListenerContext(repeat_requests=repeat)
            for form in range(3):  # the alternatives too
                forms = dict.fromkeys(range(len(u.spans)), form)
                plan = make_plan(u, context, 1, caps, *SARVAM, forms=forms)
                for s in plan.spans:
                    # with what touches the span, so a sign or a marker left against it is seen
                    seen = plan.text[max(0, s.char_start - 4) : s.char_end + 5]
                    inside = plan.text[s.char_start : s.char_end]
                    for what, pattern in TRIGGERS.items():
                        near = what in ("a rupee sign or Rs", "digits beside AM/PM")
                        if re.search(pattern, seen if near else inside):
                            bad.append((u.id, what, inside))
    assert not bad, bad[:10]


@pytest.mark.parametrize(
    ("language", "text", "surface", "value", "kind", "gone"),
    [
        ("hi-IN", "शाम को 5:30 बजे आइए।", "5:30", "17:30", "time", "को"),
        ("en-IN", "Come at 5:30 PM today.", "5:30", "17:30", "time", "PM"),
        ("en-IN", "Come at 5:30 p.m. today.", "5:30", "17:30", "time", "p.m"),
        ("en-IN", "Pay Rs. 500 now.", "500", "500", "amount", "Rs"),
        ("hi-IN", "आप ₹500 दें।", "500", "500", "amount", "₹"),
    ],
)
def test_words_written_beside_a_span_are_not_said_again(language, text, surface, value, kind, gone, caps):
    plan = make_plan(_marked(language, text, (kind, surface, value)), ListenerContext(), 1, caps, *SARVAM)
    assert gone not in plan.text, plan.text
    part = {"hi-IN": "शाम", "en-IN": "evening"}[language]
    assert plan.text.count(part) == (kind == "time"), plan.text


def test_no_pause_is_asked_between_a_quantity_and_its_unit(caps):
    u = _marked("hi-IN", "भुगतान 45 दिनों से रुका है।", ("quantity", "45", "45"))
    for level in Level:
        (s,) = make_plan(u, ListenerContext(), level, caps, *SARVAM).spans
        assert s.target.pause_after_ms == 0 and s.target.pause_before_ms > 0
    plan = make_plan(u, ListenerContext(), 1, caps, *SARVAM)
    assert "पैंतालीस दिनों" in plan.text


# --- targets, checks, clips, cache, phone numbers ---------------------------------------------------


@pytest.mark.parametrize("language", LANGS)
def test_the_measured_norms_are_loaded(language):
    norms = json.loads(targets.NORMS_PATH.read_text("utf-8"))["languages"][language]
    paused = norms["pause_after_comma"]["when_paused_ms"]["p25"]
    t = target_for("amount", "100", language, ListenerContext())
    assert t.evidence == "measured" and t.gates and t.pause_before_ms == round(paused)
    assert "FLEURS" in t.source and "not call-centre" in t.source
    assert target_for("phone", "9876543210", language, ListenerContext()).evidence == "assumed"


def test_a_pause_hidden_by_noise_is_not_measurable_and_gates_nothing(tmp_path, caps):
    u = _marked("hi-IN", "रकम 500 जमा करें", ("amount", "500", "500"))
    attempt, timing, _ = realise(make_plan(u, ListenerContext(), 0, caps, "synthetic", "synthetic-v1"), u,
                                 provider="synthetic", model="synthetic-v1", caps=caps, attempt_index=0,
                                 out_dir=tmp_path)  # fmt: skip
    audio, sr = read_wav(attempt.audio_path)
    noise = np.random.default_rng(0).normal(0, 0.5 * np.sqrt(np.mean(audio**2)), len(audio))
    write_wav(attempt.audio_path, (audio + noise).astype(np.float32), sr)
    card = checks.evaluate(attempt, u, ListenerContext(), timing, None, None, force=True)
    pauses = [c for c in card.checks if c.name.startswith("pause_")]
    assert pauses and all(not c.gate and c.value is None and "not measurable" in c.detail for c in pauses)
    assert card.spans[0].pause_before_ms is None


class CutOff(SyntheticProvider):
    """The synthetic voice with the clip cut in the middle of a vowel."""

    def synth(self, request):
        result = super().synth(request)
        audio, sr = read_wav(result.audio_path)
        loud = int(np.argmax(np.abs(audio[len(audio) // 2 :]))) + len(audio) // 2
        write_wav(result.audio_path, audio[: loud + int(0.005 * sr)], sr)
        return result.model_copy(update={"provider_timing": None})


@pytest.mark.parametrize("level", [Level.default, Level.native])
def test_a_clip_that_ends_mid_sound_is_faded_and_noted(tmp_path, caps, level):
    u = _marked("hi-IN", "आपका कोड 427913 है और बस", ("code", "427913", "427913"))
    plan = make_plan(u, ListenerContext(repeat_requests=1), level, caps, "synthetic", "synthetic-v1")
    attempt, _, events = realise(plan, u, provider=CutOff(out_dir=tmp_path / "v"), model="synthetic-v1",
                                 caps=caps, attempt_index=0, out_dir=tmp_path)  # fmt: skip
    assert attempt.status is SynthStatus.ok
    audio, sr = read_wav(attempt.audio_path)
    assert np.abs(audio[-int(0.001 * sr) :]).max() < 0.02 * np.abs(audio).max()
    (event,) = [e for e in events if e.need is Need.clean_ending]
    assert "ended mid-sound" in event.workaround


def test_a_clip_that_dies_away_is_left_alone(tmp_path, caps):
    plan = make_plan(U, ListenerContext(), 0, caps, "synthetic", "synthetic-v1")
    _, _, events = realise(plan, U, provider="synthetic", model="synthetic-v1", caps=caps, attempt_index=0,
                           out_dir=tmp_path)  # fmt: skip
    assert not [e for e in events if e.need is Need.clean_ending]


def test_a_kept_unreadable_answer_stays_in_its_own_store(tmp_path, monkeypatch):
    from natspeak.providers import sarvam

    sent = []
    monkeypatch.setattr(sarvam.SarvamProvider, "_call", lambda *a: sent.append(1) or '{"unexpected": true}')
    provider = sarvam.SarvamProvider(out_dir=tmp_path / "out")
    request = SynthRequest(provider="sarvam", model="bulbul:v3", voice="default", text="hello",
                           language="en-IN", params={})  # fmt: skip
    first, redraw = CacheStore(tmp_path / "c", "record"), CacheStore(tmp_path / "c" / "draw1", "record")
    for store in (first, first, redraw):
        assert cached_synth(provider, request, store).status is SynthStatus.error
    assert len(sent) == 2  # the same store reads its kept answer; the redraw asks the vendor
    for store in (first, redraw):
        assert len(list(store.root.glob("sarvam/*.unreadable.json"))) == 1


BENCH_PHONES = [
    ("hi-IN", "1800 102 030"), ("hi-IN", "1800 345 670"), ("hi-IN", "1800 419 220"),
    ("mr-IN", "1800 220 115"), ("mr-IN", "1800 104 050"), ("mr-IN", "022 4100 8800"),
    ("gu-IN", "1800 106 070"), ("gu-IN", "1800 512 600"), ("gu-IN", "1800 345 890"),
    ("gu-IN", "079 4600 6400"), ("en-IN", "1800 108 090"), ("en-IN", "1800 345 230"),
    ("en-IN", "1800 555 190"), ("en-IN", "080 2200 1100"), ("en-IN", "1800108090"),
    ("hi-IN", "1800-102-030"), ("mr-IN", "०२२ ४१०० ८८००"),
]  # fmt: skip


@pytest.mark.parametrize(("language", "number"), BENCH_PHONES)
def test_a_service_or_landline_number_is_read_digit_by_digit(language, number):
    from natspeak.text import spoken

    digits = [str(int(c)) for c in number if c.isdigit()]
    said = normalize(f"Call {number} now", language).text
    words = [spoken.TABLES[spoken.lang_code(language)][int(d)] for d in digits]
    assert re.findall(r"[^\s,\-]+", said)[1:-1] == words, said


def test_pause_gating_can_be_turned_off_leaving_the_rate_gate(tmp_path, caps, monkeypatch):
    u = _marked("hi-IN", "रकम 500 जमा करें", ("amount", "500", "500"))
    for gates in (True, False):
        monkeypatch.setitem(targets.config()["norms"], "pause_gates", gates)
        plan = make_plan(u, ListenerContext(), 0, caps, "synthetic", "synthetic-v1")
        attempt, timing, _ = realise(plan, u, provider="synthetic", model="synthetic-v1", caps=caps,
                                     attempt_index=0, out_dir=tmp_path / str(gates))  # fmt: skip
        card = checks.evaluate(attempt, u, ListenerContext(), timing, None, None, force=True)
        gating = {c.name for c in card.checks if c.gate and c.tier is CheckTier.timing}
        assert gating == ({"rate", "pause_before", "pause_after"} if gates else {"rate"})


# --- no forced aligner: warp only where the vendor returns word times --------------------------------


def test_the_ladder_stops_at_stitching_for_a_vendor_without_word_times(caps, monkeypatch):
    name = _marked("hi-IN", "रकम 500 जमा करें", ("amount", "500", "500"))

    def climb(provider, model):
        history = []
        while plan := next_plan(name, ListenerContext(), history, caps, provider, model):
            history.append(_tried(history, plan, name, gate="pause_before"))
        return [a.plan.level for a in history]

    assert targets.config()["planning"]["forced_aligner"] is False
    assert Level.warp not in climb(*SARVAM) and Level.warp in climb("synthetic", "synthetic-v1")
    monkeypatch.setitem(targets.config()["planning"], "forced_aligner", True)
    assert Level.warp in climb(*SARVAM)


class Untimed(SyntheticProvider):
    """The synthetic voice as a paid vendor that returns no times."""

    name = "sarvam"

    def synth(self, request):
        result = super().synth(request.model_copy(update={"provider": "synthetic", "model": "synthetic-v1"}))
        return result.model_copy(update={"provider_timing": None})


def test_without_word_times_nothing_is_aligned_warped_or_gated(tmp_path, caps, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "natspeak.timing.neural", None)  # loading it would fail here
    u = _marked("hi-IN", "रकम 500 जमा करें", ("amount", "500", "500"))
    kit = {"provider": Untimed(out_dir=tmp_path / "v"), "model": "bulbul:v3", "caps": caps,
           "store": CacheStore(tmp_path / "c", "record"), "out_dir": tmp_path}  # fmt: skip
    plan = make_plan(u, ListenerContext(), 1, caps, *SARVAM)
    attempt, timing, events = realise(plan, u, attempt_index=0, **kit)
    assert attempt.status is SynthStatus.ok and timing is None
    assert not [e for e in events if e.need is Need.word_timings]
    card = checks.evaluate(attempt, u, ListenerContext(), timing, None, None, force=True)
    timed = [c for c in card.checks if c.tier is CheckTier.timing]
    assert timed and not any(c.gate for c in timed)

    warp = make_plan(u, ListenerContext(), 3, caps, *SARVAM)
    failed, _, events = realise(warp, u, attempt_index=1, **kit)
    assert failed.status is SynthStatus.error and "word times" in failed.error
    assert [e.need for e in events].count(Need.word_timings) == 1


def test_the_loop_records_once_that_warp_was_out_of_reach(tmp_path, caps, monkeypatch):
    from natspeak.adapt import policy

    monkeypatch.setattr(policy, "can_warp", lambda provider: False)
    result = adapt(U, ListenerContext(channel="wideband", slow_pace=True, max_length_ratio=9),
                        provider="synthetic", model="synthetic-v1", caps=caps, recogniser=Deaf(),
                        out_dir=tmp_path, on_readback_miss="slow")  # fmt: skip  (to climb on a miss)
    assert Level.warp not in [a.plan.level for a in result.trace.attempts]
    events = [e for e in result.trace.friction if e.need is Need.word_timings]
    assert len(events) == 1 and "stops at stitching" in events[0].workaround
