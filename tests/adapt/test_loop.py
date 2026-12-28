"""The checks and the loop, offline: the synthetic voice, the mock recogniser, and a stand-in policy.

The stand-ins replace `loop._make_plan`, `_next_plan` and `_realise`, so these tests are about the loop and
the checks alone. Every recogniser result here is simulated.
"""

from __future__ import annotations

import numpy as np
import pytest

from voice_ai.adapt import loop
from voice_ai.adapt.checks import evaluate, hear
from voice_ai.adapt.models import (
    Attempt,
    Budget,
    CheckTier,
    ListenerContext,
    Plan,
    Recogniser,
    ShapedSpan,
    SpanScore,
    SpanTarget,
    StopReason,
    Trace,
)
from voice_ai.adapt.recognisers import SttRecogniser
from voice_ai.adapt.sim import MockRecogniser, draw, p_wrong
from voice_ai.audio import read_wav, write_wav
from voice_ai.contracts import CriticalSpan, SynthRequest, SynthStatus, Utterance
from voice_ai.providers.synthetic import SyntheticProvider
from voice_ai.stt.mock import MockTranscriber
from voice_ai.text import spoken

PHONE, CODE = "9876501234", "427913"
TEXT = f"आपका नंबर {PHONE} है और कोड {CODE} याद रखिए।"
UTTERANCE = Utterance(
    id="loop-test-1", language="hi-IN", text=TEXT,
    spans=[
        CriticalSpan(kind=kind, char_start=TEXT.index(value), char_end=TEXT.index(value) + len(value),
                     value=value)
        for kind, value in (("phone", PHONE), ("code", CODE))
    ],
)
VENDOR = {"provider": "synthetic", "model": "synthetic-v1"}
QUIET = ListenerContext(channel="wideband")
NOISY = ListenerContext(channel="phone_noisy", max_length_ratio=4.0)
PACE = {2: 0.7, 3: 0.5}


def make_plan(utterance, context, level, caps=None, *, evidence="assumed", max_rate=2.5, **_):
    """Level 0: the source. 1: digits in words, grouped. 2 and 3: the same, spoken slower."""
    text, spans, at = "", [], 0
    for i, span in enumerate(utterance.spans):
        n = len(span.value)
        groups = [3, 3, 4] if n == 10 else [3, 3]
        said = spoken.digits(span.value, utterance.language, groups) if level else span.value
        text += utterance.text[at : span.char_start]
        start = len(text)
        text += said
        at = span.char_end
        places, pos = [], start
        for part in said.split(", ") if level else []:
            places.append((pos, pos + len(part)))
            pos += len(part) + 2
        target = SpanTarget(
            kind=span.kind, language=utterance.language, rate_unit="digits_s", max_rate=max_rate,
            pause_before_ms=300, group_pause_ms=400, pause_after_ms=300, grouping=groups if level else [],
            evidence=evidence,
        )
        spans.append(ShapedSpan(span_index=i, char_start=start, char_end=len(text), groups=places, units=n,
                                target=target))
    params = {"pace": PACE[level]} if level in PACE else {}
    return Plan(level=level, text=text + utterance.text[at:], spans=spans, params=params)


def next_plan(utterance, context, history, caps=None, **_):
    level = history[-1].plan.level + 1
    return make_plan(utterance, context, level) if level <= 3 else None


class Realiser:
    """Synthesises a plan with the synthetic voice. `change` may alter the audio or the attempt's fields."""

    def __init__(self, change=None, **fields):
        self.change, self.fields, self.draws = change, fields, []

    def __call__(self, plan, utterance, *, provider, model, voice, caps, attempt_index, out_dir, store=None,
                 guard=None, previous=None, draw=0):
        self.draws.append(draw)
        request = SynthRequest(provider=provider, model=model, voice=voice, text=plan.text,
                               language=utterance.language, params=plan.params)
        result = SyntheticProvider(out_dir=out_dir).synth(request)
        audio, sr = read_wav(result.audio_path)
        if self.change:
            audio = self.change(audio, sr)
        path = out_dir / f"attempt{attempt_index}.wav"
        write_wav(path, audio, sr)
        fields = {"audio_path": path, "duration_s": len(audio) / sr, **self.fields}
        return Attempt(index=attempt_index, plan=plan, draw=draw, **fields), result.provider_timing, []


@pytest.fixture
def realiser(monkeypatch):
    def install(change=None, plans=make_plan, escalate=next_plan, **fields):
        stand_in = Realiser(change, **fields)
        monkeypatch.setattr(loop, "_make_plan", plans)
        monkeypatch.setattr(loop, "_next_plan", escalate)
        monkeypatch.setattr(loop, "_realise", stand_in)
        return stand_in

    return install


def run(tmp_path, context=QUIET, recogniser=None, **kw):
    recogniser = recogniser or MockRecogniser()
    kw = {"style": "v1"} | kw
    return loop.adapt(UTTERANCE, context, caps=None, recogniser=recogniser, out_dir=tmp_path, **VENDOR, **kw)


def click(audio, sr):
    audio = audio.copy()
    audio[len(audio) // 2] = 0.9
    return audio


class Deaf:
    """Hears nothing, so every span is wrong."""

    name, simulated = "deaf", True

    def __init__(self):
        self.calls = 0

    def transcribe(self, audio_path, language):
        self.calls += 1
        script = MockTranscriber("कुछ नहीं")
        return script.transcribe(audio_path, language)


def test_clean_case_stops_at_the_first_attempt(tmp_path, realiser):
    realiser()
    result = run(tmp_path)
    assert result.trace.stop_reason is StopReason.passed
    assert len(result.trace.attempts) == 1 and result.trace.chosen == 0
    assert result.scorecard.passed and result.scorecard.simulated
    assert result.scorecard.recogniser == "mock"
    assert all("SIMULATED" in c.detail for c in result.scorecard.checks if c.name == "span_match")
    assert result.audio_path.name == "final.wav" and result.audio_path.exists()


def test_missed_timing_targets_alone_never_escalate(tmp_path, realiser):
    realiser(plans=lambda *a, **kw: make_plan(*a, max_rate=0.1))
    result = run(tmp_path)
    missed = [c for c in result.scorecard.checks if c.tier is CheckTier.timing and not c.passed]
    assert {"rate", "pause_before"} <= {c.name for c in missed} and not any(c.gate for c in missed)
    assert len(result.trace.attempts) == 1 and result.trace.stop_reason is StopReason.passed


def test_noisy_case_escalates_in_order_and_scores_better(tmp_path, realiser):
    realiser()
    result = run(tmp_path, NOISY, MockRecogniser(seed=2))  # a fixed draw in which every level matters
    attempts = result.trace.attempts
    assert [a.plan.level for a in attempts] == list(range(len(attempts))) and len(attempts) > 1
    matched = [sum(s.correct is True for s in a.scorecard.spans) for a in attempts]
    chosen = result.trace.chosen
    assert matched[0] == 0 and matched[chosen] == 2 == max(matched)
    assert matched == sorted(matched)  # a slower reading never turns a right span wrong
    assert result.trace.stop_reason is StopReason.passed
    assert attempts[-1].scorecard.spans[0].rate < attempts[1].scorecard.spans[0].rate


def test_a_later_start_checks_level_0_only_if_it_must(tmp_path, realiser):
    realiser()
    mock = MockRecogniser()
    result = run(tmp_path, ListenerContext(channel="wideband", slow_pace=True, max_length_ratio=4.0), mock)
    assert [a.plan.level for a in result.trace.attempts] == [0, 1]
    assert result.trace.attempts[0].scorecard.recogniser is None
    assert len(mock.calls) == 1 and result.trace.chosen == 1


def test_only_plan_is_redrawn_unchanged(tmp_path, realiser):
    stand_in = realiser()
    plan = make_plan(UTTERANCE, QUIET, 1)
    result = run(tmp_path, recogniser=Deaf(), only_plan=plan, budget=Budget(max_attempts=3))
    assert [a.plan for a in result.trace.attempts] == [plan] * 3
    assert [a.draw for a in result.trace.attempts] == [0, 1, 2]
    assert stand_in.draws == [0, 0, 1, 2]  # the first is the plain length reference, not an attempt
    assert result.trace.stop_reason is StopReason.max_attempts
    assert result.scorecard.length_ratio != 1  # measured against that reference, not against itself


@pytest.mark.parametrize(
    ("budget", "fields", "reason"),
    [
        (Budget(max_attempts=2), {}, StopReason.max_attempts),
        (Budget(max_cost_inr=2.5), {"cost_inr": 1.0}, StopReason.max_cost),
        (Budget(max_latency_s=25), {"latency_ms": 10_000.0}, StopReason.max_latency),
        (Budget(max_attempts=9), {}, StopReason.no_more_levers),
    ],
)
def test_each_limit_stops_with_its_reason(tmp_path, realiser, budget, fields, reason):
    realiser(**fields)
    context = ListenerContext(channel="wideband", max_length_ratio=9.0)
    result = run(tmp_path, context, Deaf(), budget=budget, on_readback_miss="slow")
    assert result.trace.stop_reason is reason
    expected = {StopReason.no_more_levers: 4}.get(reason, 2)
    assert len(result.trace.attempts) == expected
    assert result.audio_path is not None


def test_the_trace_round_trips(tmp_path, realiser):
    realiser()
    trace = run(tmp_path, NOISY).trace
    assert Trace.model_validate_json(trace.model_dump_json()) == trace


def test_recogniser_waits_for_the_signal_gates_until_the_choice(tmp_path, realiser):
    realiser(change=click)
    deaf = Deaf()
    result = run(tmp_path, recogniser=deaf, budget=Budget(max_attempts=1))
    assert deaf.calls == 0 and result.scorecard.recogniser is None
    assert [c.name for c in result.scorecard.checks if c.gate and not c.passed] == ["clicks"]

    realiser(change=click)
    result = run(tmp_path, recogniser=deaf, budget=Budget(max_attempts=2))
    assert deaf.calls == 2  # only when choosing among the finished attempts
    assert all(a.scorecard.recogniser == "deaf" for a in result.trace.attempts)


def test_a_failed_gate_skips_the_recogniser(tmp_path):
    attempt, timing, _ = Realiser()(make_plan(UTTERANCE, QUIET, 0), UTTERANCE, voice="default", caps=None,
                                    attempt_index=0, out_dir=tmp_path, **VENDOR)
    deaf = Deaf()
    short = evaluate(attempt, UTTERANCE, QUIET, timing, attempt.duration_s / 2, deaf, 0)
    assert deaf.calls == 0 and short.length_ratio == pytest.approx(2) and not short.passed

    strict = make_plan(UTTERANCE, QUIET, 0, evidence="measured", max_rate=0.1)
    gated = evaluate(attempt.model_copy(update={"plan": strict}), UTTERANCE, QUIET, timing, None, deaf, 0)
    assert deaf.calls == 0 and any(c.gate and not c.passed for c in gated.checks)


def test_a_rejected_attempt_and_a_run_with_no_audio(tmp_path, realiser):
    realiser(status=SynthStatus.rejected, audio_path=None, duration_s=None, error="refused")
    result = run(tmp_path)
    assert result.trace.stop_reason is StopReason.failed and result.trace.chosen is None
    assert result.audio_path is None and len(result.trace.attempts) == 4


def test_a_recogniser_that_fails_stops_the_spending(tmp_path, realiser):
    realiser()

    class Broken(Deaf):
        def transcribe(self, audio_path, language):
            raise RuntimeError("no answer")

    result = run(tmp_path, recogniser=Broken())
    assert len(result.trace.attempts) == 1 and result.trace.stop_reason is StopReason.no_more_levers
    assert any("no answer" in c.detail for c in result.scorecard.checks)
    assert result.scorecard.recogniser is None and not result.scorecard.passed


def test_timing_without_vendor_times_uses_the_segmenter(tmp_path):
    attempt, _, _ = Realiser()(make_plan(UTTERANCE, QUIET, 1), UTTERANCE, voice="default", caps=None,
                               attempt_index=0, out_dir=tmp_path, **VENDOR)
    card = evaluate(attempt, UTTERANCE, QUIET, None, None, None, 0)
    assert all(s.rate for s in card.spans)
    assert any("segmenter" in c.detail for c in card.checks)


def test_noise_on_top_of_a_hot_clip_is_scaled_not_clipped(tmp_path):
    attempt, _, _ = Realiser(change=lambda a, sr: a / np.abs(a).max())(
        make_plan(UTTERANCE, NOISY, 0), UTTERANCE, voice="default", caps=None, attempt_index=0,
        out_dir=tmp_path, **VENDOR)
    mock = MockRecogniser()
    spans = [SpanScore(span_index=i, kind=s.kind) for i, s in enumerate(UTTERANCE.spans)]
    heard = hear(attempt.audio_path, UTTERANCE, attempt.plan, spans, NOISY.channel, mock)
    line, sr = read_wav(mock.calls[0])
    assert sr == 8000 and 0.9 < np.abs(line).max() <= 1.0
    assert heard.provider == "simulated:mock" and heard.model == "simulated-error-model"


def test_error_model():
    assert p_wrong(1.0, 10, 30, 0.4, True) < p_wrong(1.5, 10, 30, 0.4, True) < p_wrong(1.5, 10, 10, 0.4, True)
    assert p_wrong(1.5, 10, 10, 0.4, True) < p_wrong(1.5, 10, 10, 0.0, True)
    z = 1 / (1 + np.exp(-(-3 + 0.25 * 2)))  # at the reference rate, 10 dB, no group pause
    assert p_wrong(1.0, 6, 10, 0.0, True) == pytest.approx(1 - (1 - z) ** 6)
    assert p_wrong(1.0, 6, 10, 0.0, False) == pytest.approx(1 - (1 - z) ** 2)  # 6 syllables are 2 words
    assert draw("u", 0, 0) == draw("u", 0, 0) != draw("u", 0, 0, occurrence=1)
    with pytest.raises(LookupError):
        MockRecogniser().transcribe("nothing.wav", "hi-IN")


def test_stt_adapter(tmp_path):
    script = MockTranscriber("नमस्ते")
    recogniser = SttRecogniser(script)
    assert isinstance(recogniser, Recogniser) and recogniser.name == "mock:scripted" and recogniser.simulated
    assert recogniser.transcribe(tmp_path / "a.wav", "hi-IN").text == "नमस्ते"

    class Sarvam(MockTranscriber):
        name, models = "sarvam", ["saaras:v4"]

    sarvam = SttRecogniser(Sarvam("x"))
    sarvam.transcribe(tmp_path / "a.wav", "hi-IN")
    assert not sarvam.simulated and sarvam.transcriber.calls[0][2] == {"mode": "verbatim"}


def test_with_the_real_policy_and_realiser(tmp_path):
    from voice_ai.adapt.capabilities import load_capabilities

    result = loop.adapt(UTTERANCE, NOISY, caps=load_capabilities(), recogniser=MockRecogniser(seed=2),
                        out_dir=tmp_path, on_readback_miss="slow", style="v1", **VENDOR)
    trace = result.trace
    assert trace.stop_reason is not StopReason.failed and result.audio_path.exists()
    levels = [int(a.plan.level) for a in trace.attempts]
    assert levels[:3] == [0, 1, 2] and len(levels) <= 5  # after the top rung, say_twice may step down
    assert Trace.model_validate_json(trace.model_dump_json()) == trace
    said = loop.adapt(UTTERANCE, NOISY, caps=load_capabilities(), recogniser=MockRecogniser(seed=2),
                      out_dir=tmp_path / "again", only_plan=trace.attempts[1].plan,
                      budget=Budget(max_attempts=2), style="v1", **VENDOR)
    assert [a.draw for a in said.trace.attempts] == list(range(len(said.trace.attempts)))
    assert all(a.plan == trace.attempts[1].plan for a in said.trace.attempts)


class Priced(Deaf):
    """A deaf recogniser whose calls cost money and take time."""

    def __init__(self, cost_inr=0.0, latency_ms=0.0):
        super().__init__()
        self.cost_inr, self.latency_ms = cost_inr, latency_ms

    def estimate_cost(self, duration_s):
        return self.cost_inr

    def transcribe(self, audio_path, language):
        heard = super().transcribe(audio_path, language)
        return heard.model_copy(update={"cost_inr": self.cost_inr, "latency_ms": self.latency_ms})


@pytest.mark.parametrize("change", [None, click, lambda a, sr: click(a, sr) if len(a) % 2 else a])
@pytest.mark.parametrize("cap", [0.4, 0.6, 1.1, 1.2, 1.5, 2.0, 2.3])
def test_the_spend_cap_covers_speech_to_text(tmp_path, realiser, change, cap):
    realiser(change=change, cost_inr=0.5)
    deaf = Priced(cost_inr=0.4)
    result = run(tmp_path, ListenerContext(channel="wideband", max_length_ratio=9.0), deaf,
                 budget=Budget(max_cost_inr=cap))
    spent = sum(a.total_cost_inr for a in result.trace.attempts)
    assert spent <= max(cap, 0.5) + 1e-9  # the first synthesis is always made
    assert spent == pytest.approx(0.5 * len(result.trace.attempts) + 0.4 * deaf.calls)


def test_a_spend_cap_refusal_from_the_real_realiser_stops_the_run(tmp_path, monkeypatch):
    from voice_ai.adapt import realise
    from voice_ai.adapt.capabilities import load_capabilities
    from voice_ai.cost.guard import OverBudget

    send, sent = realise.cached_synth, []

    def capped(*args, **kwargs):
        sent.append(1)
        if len(sent) > 1:
            raise OverBudget("the cap is reached")
        return send(*args, **kwargs)

    monkeypatch.setattr(realise, "cached_synth", capped)
    result = loop.adapt(UTTERANCE, NOISY, caps=load_capabilities(), recogniser=Deaf(), out_dir=tmp_path,
                        style="v1", **VENDOR)
    assert result.trace.stop_reason is StopReason.max_cost
    assert [a.status for a in result.trace.attempts] == [SynthStatus.ok, SynthStatus.error]
    assert len(sent) == 2 and result.trace.chosen == 0


@pytest.mark.parametrize("change", [None, click])
def test_final_scoring_keeps_to_the_latency_cap(tmp_path, realiser, change):
    realiser(change=change, latency_ms=1000.0)
    deaf = Priced(latency_ms=9000.0)
    result = run(tmp_path, ListenerContext(channel="wideband", max_length_ratio=9.0), deaf,
                 budget=Budget(max_latency_s=3))
    assert result.trace.stop_reason is StopReason.max_latency
    assert deaf.calls == (0 if change else 1)  # the loop's own call for attempt 0, and no more


def test_cpu_time_is_not_counted_twice(tmp_path, realiser):
    realiser(latency_ms=1000.0, cpu_s=1.0)  # realise() puts its CPU work into latency_ms already
    result = run(tmp_path, recogniser=Deaf(), budget=Budget(max_latency_s=2.5))
    assert len(result.trace.attempts) == 2


def test_using_every_attempt_is_reported_even_if_the_policy_gives_up(tmp_path, realiser):
    realiser()
    result = run(tmp_path, ListenerContext(channel="wideband", max_length_ratio=9.0), Deaf(),
                 budget=Budget(max_attempts=4))
    assert result.trace.stop_reason is StopReason.max_attempts


@pytest.mark.parametrize("value", [0.0, np.nan])
def test_unusable_audio_is_neither_transcribed_nor_returned(tmp_path, realiser, value):
    realiser(change=lambda a, sr: np.full_like(a, value))
    deaf = Deaf()
    result = run(tmp_path, recogniser=deaf)
    assert deaf.calls == 0 and result.audio_path is None and result.trace.chosen is None
    assert result.trace.stop_reason is StopReason.failed


def test_an_unenforced_length_cap_is_recorded(tmp_path, realiser):
    stand_in = realiser()

    def level_0_fails(plan, utterance, **kw):
        attempt, timing, events = stand_in(plan, utterance, **kw)
        if not plan.level:
            attempt = Attempt(index=attempt.index, plan=plan, status=SynthStatus.rejected, error="refused")
        return attempt, timing, events

    loop._realise = level_0_fails  # the fixture's monkeypatch restores it
    result = run(tmp_path, ListenerContext(channel="wideband", max_length_ratio=1.0))
    (length,) = [c for c in result.scorecard.checks if c.name == "length"]
    assert not length.passed and not length.gate and "not enforced" in length.detail


def test_stt_adapter_estimates_the_cost(tmp_path):
    class Sarvam(MockTranscriber):
        name, models = "sarvam", ["saaras:v4", "other"]

        def estimate_cost(self, duration_s, model=None):
            return duration_s * (2 if model else 1)

    assert SttRecogniser(Sarvam("x")).estimate_cost(3.0) == 3.0
    assert SttRecogniser(Sarvam("x"), "other").estimate_cost(3.0) == 6.0


class Hears:
    """Finds the phone number and the code, or not, by what each call is scripted to hear."""

    name, simulated = "scripted", True

    def __init__(self, *heard):
        self.heard, self.calls = list(heard), 0

    def transcribe(self, audio_path, language):
        text = self.heard[self.calls]
        self.calls += 1
        return MockTranscriber(text).transcribe(audio_path, language)


FROM_TEXT = ListenerContext(channel="wideband", slow_pace=True, max_length_ratio=9.0)


def same_level(utterance, context, history, caps=None, **_):
    """Another level 1 plan each time, longer than the last."""
    plan = make_plan(utterance, context, 1)
    return plan.model_copy(update={"text": plan.text + " जी" * len(history)})


@pytest.mark.parametrize(
    "rewritten, plain, chosen",
    [
        (("कुछ नहीं", "कुछ नहीं"), "कुछ नहीं", 1),  # a tie: earliest rewritten
        (("कुछ नहीं", CODE), CODE, 2),  # the best rewritten one, still tied with the plain reading
        ((CODE, CODE), "कुछ नहीं", 1),
        (("कुछ नहीं", "कुछ नहीं"), CODE, 0),  # the plain reading only when more was heard in it
    ],
)
def test_after_a_start_at_level_1_the_plain_reading_must_be_strictly_better(
    tmp_path, realiser, rewritten, plain, chosen
):
    realiser(escalate=same_level)
    ears = Hears(*rewritten, plain)
    result = run(tmp_path, FROM_TEXT, ears, budget=loop.Budget(max_attempts=3, max_cost_inr=99))
    assert ears.calls == 3 and [a.plan.level for a in result.trace.attempts] == [0, 1, 1]
    assert result.trace.chosen == chosen


def test_max_level_keeps_the_delivery_levers_off_whichever_gate_fails(tmp_path, realiser):
    realiser(change=click)
    result = run(tmp_path, FROM_TEXT, max_level=loop.Level.text)
    assert [a.plan.level for a in result.trace.attempts] == [0, 1]
    assert result.trace.stop_reason is StopReason.no_more_levers and result.trace.chosen == 1
    longer = run(tmp_path / "b", FROM_TEXT)
    assert max(a.plan.level for a in longer.trace.attempts) > 1  # what the limit prevents


def test_a_value_said_twice_has_room_in_the_default_length_cap(tmp_path):
    """Style v3, the default, repeats a code, which would break the cap made for one reading."""
    from voice_ai.adapt.capabilities import load_capabilities
    from voice_ai.contracts import CriticalSpan

    def spoken_at(text, kind, value, context, **kw):
        a = text.index(value)
        span = CriticalSpan(kind=kind, value=value, char_start=a, char_end=a + len(value))
        done = loop.adapt(Utterance(id="u", language="en-IN", text=text, spans=[span]), context,
                          caps=load_capabilities(), recogniser=Deaf(), out_dir=tmp_path, **VENDOR, **kw)
        return done.trace

    trace = spoken_at("Your code is 482113.", "code", "482113", ListenerContext(slow_pace=True))
    assert trace.context.length_cap == 3.2
    assert trace.attempts[1].plan.style == "v3" and trace.attempts[1].plan.text.count("four eight two") == 2
    once = {"style_options": {"repeat": False}}
    for kind, context, how, cap in (
        ("code", ListenerContext(max_length_ratio=2.0), {}, 2.0),  # the caller's own cap is kept
        ("code", ListenerContext(), once, 1.6), ("code", ListenerContext(), {"style": "v1"}, 1.6),
        ("quantity", ListenerContext(), {}, 1.6),
    ):  # fmt: skip
        assert spoken_at("Your code is 482113.", kind, "482113", context, **how).context.length_cap == cap
