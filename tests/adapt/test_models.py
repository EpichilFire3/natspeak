import pytest
from pydantic import ValidationError

from voice_ai.adapt import models as m
from voice_ai.contracts import SpanKind, Verdict


def _target(**kw):
    base = dict(kind=SpanKind.code, language="hi-IN", rate_unit="digits_s", max_rate=2.5,
                group_pause_ms=350, grouping=[3, 3])  # fmt: skip
    return m.SpanTarget(**{**base, **kw})


def _span(**kw):
    base = dict(span_index=0, char_start=4, char_end=20, groups=[(4, 11), (13, 20)], units=6,
                target=_target())  # fmt: skip
    return m.ShapedSpan(**{**base, **kw})


def _plan(**kw):
    base = dict(level=1, text="कोड चार दो सात, नौ एक तीन है।", spans=[_span()],
                levers=[m.LeverUse(lever="grouping", span_index=0)])  # fmt: skip
    return m.Plan(**{**base, **kw})


def _check(passed=True, gate=True):
    return m.Check(name="rate", passed=passed, tier=0, gate=gate, span_index=0, value=2.0, unit="digits/s")


def _card(**kw):
    base = dict(checks=[_check()], spans=[m.SpanScore(span_index=0, kind="code", correct=True)],
                duration_s=3.1, length_ratio=1.3, recogniser="mock", simulated=True)  # fmt: skip
    return m.Scorecard(**{**base, **kw})


def _friction():
    return m.FrictionEvent(
        provider="sarvam", model="bulbul:v3", need="span_pace", reason="missing", offered="request pace",
        workaround="stitched span", cost_inr=0.05, utterance_id="u1", attempt_index=1, language="hi-IN",
        span_kind="code",
    )  # fmt: skip


def _trace(**kw):
    attempt = m.Attempt(index=0, plan=m.Plan(level=0, text="कोड 427913 है।"), audio_path="a.wav",
                        scorecard=_card())  # fmt: skip
    base = dict(utterance_id="u1", provider="synthetic", model="synthetic-v1", context=m.ListenerContext(),
                attempts=[attempt], chosen=0, stop_reason="passed", friction=[_friction()])  # fmt: skip
    return m.Trace(**{**base, **kw})


ROUND_TRIP = [
    m.ListenerContext(channel="phone_noisy", repeat_requests=2, slow_pace=True),
    m.Budget(),
    _target(),
    _plan(),
    _card(),
    _trace(),
    m.AdaptResult(audio_path="a.wav", sample_rate=8000, scorecard=_card(), trace=_trace()),
    _friction(),
    m.CapabilityRow(provider="sarvam", model="bulbul:v3", need="request_pace", native="pace",
                    verdict=Verdict.works, lo=0.5, hi=2.0),  # fmt: skip
    m.BenchRow(run_id="r1", utterance_id="u1", language="gu-IN", provider="synthetic", model="synthetic-v1",
               channel="phone", condition="adaptive", span_index=0, kind="code",
               handled=True, correct=False, recogniser="mock", simulated=True),  # fmt: skip
]


@pytest.mark.parametrize("obj", ROUND_TRIP, ids=lambda o: type(o).__name__)
def test_json_round_trip(obj):
    assert type(obj).model_validate_json(obj.model_dump_json()) == obj


def test_unknown_fields_are_refused():
    with pytest.raises(ValidationError):
        m.ListenerContext(volume=2)


@pytest.mark.parametrize("kw", [{"repeat_requests": -1}, {"max_length_ratio": 0.9}, {"channel": "satellite"}])
def test_bad_context(kw):
    with pytest.raises(ValidationError):
        m.ListenerContext(**kw)


def test_target_rejects_bad_rate_and_group():
    for kw in ({"max_rate": 0}, {"grouping": [3, 0]}, {"pause_before_ms": -1}):
        with pytest.raises(ValidationError):
            _target(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"char_end": 4, "groups": []},
        {"groups": [(3, 8)]},
        {"groups": [(4, 11), (10, 20)]},
        {"groups": [(4, 21)]},
    ],
)
def test_bad_shaped_span(kw):
    with pytest.raises(ValidationError):
        _span(**kw)


def test_plan_rules():
    with pytest.raises(ValidationError):
        _plan(text="कोड")  # the span runs past the text
    with pytest.raises(ValidationError):
        _plan(level=0)  # level 0 takes no levers
    with pytest.raises(ValidationError):
        _plan(spans=[_span(occurrence=1)])
    assert _plan(spans=[_span(occurrence=1)], say_twice=True).say_twice


def test_scorecard_passed():
    assert _card().passed
    assert _card(checks=[_check(passed=False, gate=False)]).passed
    assert not _card(checks=[_check(passed=False)]).passed
    assert not _card(spans=[m.SpanScore(span_index=0, kind="code", correct=False)]).passed
    assert not _card(recogniser=None).passed  # signal checks alone never stop the loop
    assert _card(spans=[m.SpanScore(span_index=0, kind="address")]).passed  # unmatchable does not block


def test_trace_rules():
    with pytest.raises(ValidationError):
        _trace(chosen=1)
    with pytest.raises(ValidationError):
        _trace(chosen=None)
    with pytest.raises(ValidationError):
        _trace(attempts=[m.Attempt(index=1, plan=_plan(), audio_path="a.wav")])
    assert _trace(attempts=[], chosen=None, stop_reason="failed").chosen is None


def test_capability_usable_only_when_probed_to_work():
    row = dict(provider="elevenlabs", model="eleven_v3", need="request_pace")
    assert not m.CapabilityRow(**row).usable
    assert not m.CapabilityRow(**row, native="speed").usable
    assert not m.CapabilityRow(**row, native="speed", verdict="ignored").usable
    assert m.CapabilityRow(**row, native="speed", verdict="works").usable
    with pytest.raises(ValidationError):
        m.CapabilityRow(**row, verdict="works")


def test_bench_row_needs_a_scorer():
    row = dict(run_id="r", utterance_id="u", language="en-IN", provider="p", model="m", channel="phone",
               condition="level0", span_index=0, kind="amount", handled=True)  # fmt: skip
    assert m.BenchRow(**row, correct=None, error="synthesis failed").correct is None
    with pytest.raises(ValidationError):
        m.BenchRow(**row, correct=True)
    with pytest.raises(ValidationError):
        m.BenchRow(**row, correct=True, recogniser="x", error="synthesis failed")


# --- regressions from the design review -----------------------------------------------------------

from voice_ai.bench import data  # noqa: E402
from voice_ai.cost.guard import load_prices  # noqa: E402
from voice_ai.text.spoken import say  # noqa: E402


@pytest.mark.parametrize("n", range(1, 17))
def test_group_sizes_never_leave_a_single_digit_behind(n):
    sizes = m.group_sizes(n)
    assert sum(sizes) == n
    assert n == 1 or all(2 <= g <= 4 for g in sizes)


def test_group_sizes_follow_the_table():
    assert [m.group_sizes(n) for n in (4, 6, 10, 11)] == [[2, 2], [3, 3], [3, 3, 4], [3, 3, 3, 2]]
    said = say("phone", "18001234567", "en-IN", groups=m.group_sizes(11))
    assert [len(g.split()) for g in said.split(", ")] == [3, 3, 3, 2]
    with pytest.raises(ValidationError):  # the fixed 3-3-4 list on an 11-digit number
        _span(target=_target(grouping=[3, 3, 4]), units=11)


def test_span_rate_excludes_pauses_inside_the_span():
    assert m.span_rate(10, 1.0, 5.8, (0.4, 0.4)) == pytest.approx(2.5)


def test_unmeasured_targets_cannot_gate():
    late = m.Check(name="pause_before", passed=False, tier=1, span_index=0)
    with pytest.raises(ValidationError, match="not been measured"):
        m.Attempt(index=0, plan=_plan(), scorecard=_card(checks=[late]))
    measured = _plan(spans=[_span(target=_target(evidence="measured"))])
    assert m.Attempt(index=0, plan=measured, scorecard=_card(checks=[late]))
    soft = late.model_copy(update={"gate": False})
    assert m.Attempt(index=0, plan=_plan(), scorecard=_card(checks=[soft])).scorecard.passed


def test_length_cap_relaxes_only_after_two_repeat_requests():
    assert [m.ListenerContext(repeat_requests=n).length_cap for n in (0, 1, 2, 5)] == [1.6, 1.6, 3.0, 3.0]


def test_plan_states_that_contradict_the_design_are_refused():
    again = _span(occurrence=1)
    for kw in (
        {"say_twice": True},  # nothing is repeated
        {"spans": [_span(), _span()]},
        {"spans": [_span(), again, _span(span_index=1, occurrence=1)], "say_twice": True},
        {"params": {"pace": 0.5}},  # level 1 is text only
        {"levers": [m.LeverUse(lever="warp_rate")]},
        {"level": 0, "levers": []},  # groups at level 0
    ):
        with pytest.raises(ValidationError):
            _plan(**kw)
    with pytest.raises(ValidationError):
        _span(units=0)


def test_attempt_carries_what_checks_need():
    twice = _plan(spans=[_span(), _span(occurrence=1)], say_twice=True)
    with pytest.raises(ValidationError):
        m.Attempt(index=0, plan=twice, audio_path="a.wav")
    a = m.Attempt(index=0, plan=twice, audio_path="a.wav", repeat_start_s=2.0, joins_s=[1.0],
                  cost_inr=0.2, scorecard=_card(stt_cost_inr=0.05, stt_latency_ms=300))  # fmt: skip
    assert a.total_cost_inr == pytest.approx(0.25)
    with pytest.raises(ValidationError):
        m.Attempt(index=0, plan=_plan(), status="rejected", audio_path="a.wav")
    with pytest.raises(ValidationError):
        _trace(stop_reason="failed")


def test_verdict_does_not_carry_to_an_unprobed_language():
    row = m.CapabilityRow(provider="p", model="m", need="request_pace", native="pace", verdict="works",
                          languages=["hi-IN", "mr-IN"])  # fmt: skip
    assert row.usable_for("hi-IN") and not row.usable_for("gu-IN")


def test_stitching_needs_request_pace_to_slow_a_span():
    def row(need, verdict):
        return m.CapabilityRow(provider="p", model="m", need=need, native="x", verdict=verdict,
                               languages=["hi-IN"])  # fmt: skip

    none = row("span_pace", "untested")
    assert m.span_slowing_lever(row("request_pace", "works"), none, "hi-IN") == m.Lever.stitch_span
    assert m.span_slowing_lever(row("request_pace", "ignored"), none, "hi-IN") == m.Lever.warp_rate
    assert m.span_slowing_lever(row("request_pace", "works"), none, "gu-IN") == m.Lever.warp_rate


def test_no_span_leaves_the_denominator():
    row = dict(run_id="r", utterance_id="u", language="en-IN", provider="p", model="m", channel="phone",
               condition="level2", span_index=0, kind="amount", handled=True)  # fmt: skip
    with pytest.raises(ValidationError):
        m.BenchRow(**row, correct=None)
    assert not m.BenchRow(**row, correct=None, error="rejected").counted_correct
    scored = m.BenchRow(**row, correct=True, recogniser="x", transcript="12450 rupees", heard="12450 rupees")
    assert scored.counted_correct and m.BenchRow.model_validate_json(scored.model_dump_json()) == scored


def test_redraw_control_and_tuning_split_exist():
    assert m.Condition("redraw") is m.Condition.redraw
    bench = {u.text for language in data.LANGUAGES for u in data.load(language)}
    dev = [u for language in data.LANGUAGES for u in data.generate(language, 6, seed=1000)]
    assert not bench & {u.text for u in dev}


def test_planned_vendor_runs_fit_the_money():
    """The run plan in docs/adapt-design.md section 7, against data/bench and the list prices."""
    prices = load_prices()

    def chars(per_language):
        source = shaped = 0
        for language in data.LANGUAGES:
            for u in data.load(language)[:per_language]:
                text = u.text
                for s in reversed(u.spans):
                    text = text[: s.char_start] + say(s.kind, s.value, language) + text[s.char_end :]
                source, shaped = source + len(u.text), shaped + len(text)
        return source, shaped

    assert m.ceiling_chars(*chars(10), max_attempts=3) <= 36_000  # ElevenLabs characters set aside
    source, shaped = chars(30)
    total = m.ceiling_chars(source, shaped, max_attempts=5) + 3 * shaped  # plus level1 to level3
    assert total * prices["providers"]["sarvam"]["models"]["bulbul:v3"]["price"] / 10_000 < 700
