import json
from functools import partial

import pytest

from natspeak.adapt import targets
from natspeak.adapt.capabilities import Capabilities, load_capabilities
from natspeak.adapt.models import (
    TEXT_LEVERS,
    Attempt,
    CapabilityRow,
    Channel,
    Level,
    Lever,
    ListenerContext,
    Need,
    Scorecard,
    SpanScore,
)
from natspeak.adapt.policy import make_plan, next_plan, repeat_start
from natspeak.adapt.targets import target_for
from natspeak.bench import data
from natspeak.contracts import CriticalSpan, Utterance
from natspeak.text import spoken
from natspeak.text.entities import match

# The cases of this file are style v1, which the stored benchmark runs were made in.
make_plan, next_plan = partial(make_plan, style="v1"), partial(next_plan, style="v1")
LANGS = list(data.LANGUAGES)
CONTEXTS = [
    ListenerContext(),
    ListenerContext(channel="wideband"),
    ListenerContext(channel="phone_noisy", repeat_requests=1, slow_pace=True),
    ListenerContext(channel="phone_noisy", repeat_requests=2),
]
VENDORS = [("sarvam", "bulbul:v3"), ("synthetic", "synthetic-v1"), ("elevenlabs", "eleven_v3")]


@pytest.fixture(autouse=True)
def no_norms(monkeypatch, tmp_path):
    """Tests see the assumed starting targets whether or not norms have been measured in this checkout."""
    monkeypatch.setattr(targets, "NORMS_PATH", tmp_path / "absent.json")


@pytest.fixture
def caps(tmp_path):
    return load_capabilities(tmp_path)  # documented rows only


def _working(provider, model, need, native, languages=LANGS, **kw):
    return CapabilityRow(
        provider=provider, model=model, need=need, native=native, verdict="works", languages=languages, **kw
    )


def _natives(plan):
    return [u for u in plan.levers if u.lever in (Lever.pace_request, Lever.pause_markup) or u.param]


def _attempt(history, plan, utterance, correct=False, duration=None, rate=None):
    scores = [
        SpanScore(span_index=i, kind=s.kind, correct=correct, rate=rate)
        for i, s in enumerate(utterance.spans)
    ]
    return Attempt(
        index=len(history),
        plan=plan,
        audio_path="a.wav",
        duration_s=duration or plan.predicted_duration_s or len(utterance.text) / 12,
        repeat_start_s=1.0 if plan.say_twice else None,
        scorecard=Scorecard(duration_s=1, length_ratio=1, recogniser="mock", spans=scores),
    )


def _climb(utterance, context, caps, provider, model, on_miss="slow", **kw):
    history = []
    while (
        plan := next_plan(utterance, context, history, caps, provider, model, on_readback_miss=on_miss)
    ) is not None:
        history.append(_attempt(history, plan, utterance, **kw))
        assert len(history) <= 5
    return [a.plan for a in history]


@pytest.mark.parametrize("language", LANGS)
def test_every_bench_utterance_at_every_level(language, caps):
    for u in data.load(language):
        for context in CONTEXTS:
            for level in Level:
                for provider, model in VENDORS:
                    plan = make_plan(u, context, level, caps, provider, model, baseline_s=5.0)
                    assert [s.span_index for s in plan.spans] == list(range(len(u.spans)))
                    assert all(s.handled and s.units for s in plan.spans)
                    assert plan.predicted_duration_s > 0
                    for s, c in zip(plan.spans, u.spans, strict=True):
                        said = plan.text[s.char_start : s.char_end]
                        if level is Level.default:
                            assert (s.char_start, s.char_end) == (c.char_start, c.char_end)
                        else:
                            assert not any(ch.isdigit() for ch in said), (u.id, said)
                            assert match(c.kind, c.value, said, language).found, (u.id, said)
                            assert all(plan.text[a:b] for a, b in s.groups)
                    if level is Level.default:
                        assert plan.text == u.text and not plan.levers
                        assert not any(s.groups for s in plan.spans)
                    if level is Level.text:
                        assert not plan.params and {x.lever for x in plan.levers} <= TEXT_LEVERS
                    if level is Level.warp:
                        assert not plan.params and not _natives(plan)
                        assert all(x.value >= 0.72 for x in plan.levers if x.lever is Lever.warp_rate)


def _utterance(language, before, surface, after, kind, value):
    text = before + surface + after
    span = CriticalSpan(kind=kind, char_start=len(before), char_end=len(before) + len(surface), value=value)
    return Utterance(id="u1", language=language, text=text, spans=[span])


CODE = _utterance("hi-IN", "आपका कोड ", "427913", " है।", "code", "427913")


def test_digits_are_grouped_by_the_target_and_commas_draw_the_pauses(caps):
    plan = make_plan(CODE, ListenerContext(), 1, caps, "sarvam", "bulbul:v3")
    assert plan.text == "आपका कोड, चार दो सात, नौ एक तीन है।"  # no comma before "है"
    (s,) = plan.spans
    assert [plan.text[a:b] for a, b in s.groups] == ["चार दो सात", "नौ एक तीन"]
    assert s.units == 6 and s.target.grouping == [3, 3]
    phone = _utterance("en-IN", "Call ", "98765 43210", " today.", "phone", "9876543210")
    plan = make_plan(phone, ListenerContext(), 1, caps, "sarvam", "bulbul:v3")
    assert plan.text == "Call, nine eight seven, six five four, three two one zero, today."


def test_no_comma_splits_a_value_from_its_unit_or_suffix(caps):
    u = _utterance("gu-IN", "તે ", "65", " દિવસથી છે.", "quantity", "65")
    assert make_plan(u, ListenerContext(), 1, caps, "sarvam", "bulbul:v3").text.endswith("પાંસઠ દિવસથી છે.")
    u = _utterance("gu-IN", "તારીખ ", "09/10/2027", "ના રોજ.", "date", "2027-10-09")
    assert "સત્તાવીસના" in make_plan(u, ListenerContext(), 1, caps, "sarvam", "bulbul:v3").text


def test_unsayable_value_is_passed_through(caps):
    u = _utterance("en-IN", "Pay ", "a lot", " now.", "amount", "99999999999")
    plan = make_plan(u, ListenerContext(), 1, caps, "sarvam", "bulbul:v3")
    assert plan.text == u.text and not plan.spans[0].handled and not plan.levers
    with pytest.raises(ValueError):
        make_plan(u, ListenerContext(), 1, caps, "sarvam", "bulbul:v3", say_twice=0)


def test_say_twice_appends_one_second_reading(caps):
    plan = make_plan(CODE, ListenerContext(), 1, caps, "sarvam", "bulbul:v3", say_twice=0)
    first, again = plan.spans
    assert (again.span_index, again.occurrence) == (0, 1)
    assert plan.text[again.char_start : again.char_end] == plan.text[first.char_start : first.char_end]
    assert first.char_end < repeat_start(plan) == plan.text.index("दोबारा सुनिए")


def test_targets_scale_with_context_and_are_assumed():
    base = target_for("phone", "9876543210", "hi-IN", ListenerContext())
    assert (base.max_rate, base.pause_before_ms, base.group_pause_ms) == (2.5, 300, 400)
    assert base.grouping == [3, 3, 4] and base.evidence == "assumed" and not base.gates
    hard = target_for(
        "phone", "9876543210", "hi-IN", ListenerContext(channel=Channel.phone_noisy, repeat_requests=2)
    )
    assert hard.max_rate == pytest.approx(2.5 * 0.9 * 0.75, abs=1e-3)
    assert hard.group_pause_ms == round(400 * 1.15 * 1.5)


def test_human_norms_override_number_kinds_only(monkeypatch, tmp_path):
    path = tmp_path / "norms.json"
    path.write_text(
        json.dumps({"languages": {"hi-IN": {
            "pause_after_comma": {"when_paused_ms": {"n": 200, "p25": 210, "median": 300}},
            "numbers": {"words": {"rate_syl_per_s": {"n": 90, "p75": 5.1}},
                        "digits": {"rate_syl_per_s": {"n": 4, "p75": 9.0}}},
        }}})
    )  # fmt: skip
    monkeypatch.setattr(targets, "NORMS_PATH", path)
    t = target_for("amount", "100", "hi-IN", ListenerContext())
    assert (t.max_rate, t.pause_before_ms, t.group_pause_ms, t.pause_after_ms) == (5.1, 210, 0, 210)
    assert t.gates and "n=90" in t.source
    assert not target_for("amount", "100", "hi-IN", ListenerContext(channel="phone_noisy")).gates
    for kind, value, language in [("phone", "9876543210", "hi-IN"), ("name", "x", "hi-IN"),
                                  ("amount", "100", "mr-IN")]:  # fmt: skip
        assert target_for(kind, value, language, ListenerContext()).evidence == "assumed"


def test_measured_capabilities_replace_documented_ones(tmp_path):
    documented = load_capabilities(tmp_path).lookup("sarvam", "bulbul:v3", "default", "request_pace")
    assert documented.verdict == "untested"
    row = _working("sarvam", "bulbul:v3", Need.request_pace, "pace", ["hi-IN"])
    (tmp_path / "capabilities.json").write_text(json.dumps([row.model_dump(mode="json")]))
    caps = load_capabilities(tmp_path)
    got = caps.lookup("sarvam", "bulbul:v3", "default", Need.request_pace)
    assert got.usable_for("hi-IN") and not got.usable_for("gu-IN") and (got.lo, got.hi) == (0.5, 2.0)
    assert not caps.lookup("sarvam", "bulbul:v3", "other", Need.request_pace).usable
    assert caps.lookup("nobody", "m", "default", Need.seed).native is None


def test_native_controls_only_when_usable_for_the_language(caps):
    pace = Capabilities([_working("v", "m", Need.request_pace, "pace", ["hi-IN"], lo=0.5, hi=2.0)])
    for u in [x for lang in LANGS for x in data.load(lang)]:
        for context in CONTEXTS:
            plan = make_plan(u, context, 2, pace, "v", "m")
            if u.language != "hi-IN":
                assert not plan.params and not _natives(plan)
    # One short code in a sentence is slowed by stitching; after a repeat request the whole request is slowed.
    before = "नमस्ते, आपके खाते की जानकारी के लिए आपका कोड "
    u = _utterance("hi-IN", before, "4279", " है, इसे किसी को न बताएँ।", "code", "4279")
    plan = make_plan(u, ListenerContext(), 2, pace, "v", "m")
    assert not plan.params and [x.param for x in plan.levers if x.lever is Lever.stitch_span] == ["pace"]
    plan = make_plan(u, ListenerContext(repeat_requests=1), 2, pace, "v", "m")
    assert 0.7 <= plan.params["pace"] < 1 and not any(x.lever is Lever.stitch_span for x in plan.levers)
    breaks = Capabilities([_working("v", "m", Need.exact_pause, "break_ms")])
    plan = make_plan(u, ListenerContext(), 2, breaks, "v", "m")
    assert plan.params["breaks"] and any(x.lever is Lever.pause_markup for x in plan.levers)


@pytest.mark.parametrize("language", LANGS)
def test_next_plan_never_repeats_and_ends_within_five(language, caps):
    for u in data.load(language):
        for context in CONTEXTS:
            for provider, model in VENDORS:
                plans = _climb(u, context, caps, provider, model)
                assert plans[0].level is Level.default and 2 <= len(plans) <= 5
                keys = [p.model_dump_json(exclude={"predicted_duration_s", "spans"}) for p in plans]
                assert len(set(keys)) == len(keys)
                baseline = len(u.text) / 12
                for p in plans[1:]:
                    assert p.predicted_duration_s <= baseline * context.length_cap * 1.1 + 1e-6
                expected = Level.native if context.repeat_requests >= 2 else Level.text
                assert plans[1].level >= expected


def test_next_plan_stops_after_a_pass_and_tightens_after_a_miss(caps):
    context = ListenerContext()
    SLOW = (caps, "synthetic", "synthetic-v1", "default", "slow")
    first = next_plan(CODE, context, [], *SLOW)
    passed = [_attempt([], first, CODE, correct=True, duration=4.0)]
    assert next_plan(CODE, context, passed, *SLOW) is None
    asked = ListenerContext(repeat_requests=1)
    assert next_plan(CODE, asked, passed, *SLOW).level is Level.text

    long = _utterance("hi-IN", "नमस्ते, आपके खाते की पूरी जानकारी इस संदेश में दी जा रही है। आपका कोड ", "4279",
                      " है, इसे किसी को न बताएँ और संभालकर रखें।", "code", "4279")  # fmt: skip
    history = []
    for _ in range(3):
        plan = next_plan(long, context, history, *SLOW)
        history.append(_attempt(history, plan, long, duration=10.0, rate=2.6))
    assert [a.plan.level for a in history] == [0, 1, 2]
    stitched = next(x for x in history[-1].plan.levers if x.lever is Lever.stitch_span)
    assert stitched.value == 0.7  # 2.2 / 2.6, tightened twice, then held at the native floor
    open_loop = make_plan(long, context, 2, caps, "synthetic", "synthetic-v1")
    assert next(x for x in open_loop.levers if x.lever is Lever.stitch_span).value == 0.73  # 2.2 / 3.0
    assert history[-1].plan.spans[0].target.max_rate == 2.2  # the target itself is not moved


def test_the_repeated_span_is_the_missed_one_and_is_dropped_over_the_cap(caps):
    text = "नाम रमा है, रकम ₹500 है।"
    u = Utterance(id="u2", language="hi-IN", text=text, spans=[
        CriticalSpan(kind="name", char_start=4, char_end=7, value="रमा"),
        CriticalSpan(kind="amount", char_start=16, char_end=20, value="500"),
    ])  # fmt: skip
    plans = _climb(u, ListenerContext(max_length_ratio=10), caps, "sarvam", "bulbul:v3")
    twice = next(p for p in plans if p.say_twice)
    assert [s.span_index for s in twice.spans if s.occurrence] == [1]  # amount before name
    tight = _climb(u, ListenerContext(max_length_ratio=1.0), caps, "sarvam", "bulbul:v3")
    assert not any(p.say_twice for p in tight)
    assert spoken.say("amount", "500", "hi-IN") in twice.text[repeat_start(twice) :]


def _marked(language, text, *spans):
    """An utterance with each (kind, surface, value) marked at its next occurrence in `text`."""
    marked, pos = [], 0
    for kind, surface, value in spans:
        a = text.index(surface, pos)
        pos = a + len(surface)
        marked.append(CriticalSpan(kind=kind, char_start=a, char_end=pos, value=value))
    return Utterance(id="u3", language=language, text=text, spans=marked)


def _shaped_text(utterance, caps):
    return make_plan(utterance, ListenerContext(), 1, caps, "sarvam", "bulbul:v3").text


def test_words_are_not_glued_to_what_is_written_against_a_value(caps):
    u = _marked("en-IN", "It weighs 15kg, 10km away.", ("quantity", "15", "15"), ("quantity", "10", "10"))
    plan = make_plan(u, ListenerContext(), 1, caps, "sarvam", "bulbul:v3")
    assert "fifteen kg" in plan.text and "ten km" in plan.text
    for s, c in zip(plan.spans, u.spans, strict=True):
        assert match(c.kind, c.value, plan.text[: s.char_end], "en-IN").found
    u = _marked("hi-IN", "15kg का, 45दिनों से", ("quantity", "15", "15"), ("quantity", "45", "45"))
    assert "पंद्रह kg का" in _shaped_text(u, caps) and "पैंतालीस दिनों" in _shaped_text(u, caps)
    u = _marked("en-IN", "Pay ₹5009876543210", ("amount", "₹500", "500"),
                ("phone", "9876543210", "9876543210"))  # fmt: skip
    assert "rupees nine eight seven" in _shaped_text(u, caps)
    u = _marked("en-IN", "Rs500 due", ("amount", "500", "500"))
    assert _shaped_text(u, caps).startswith("five hundred rupees")
    u = _marked("mr-IN", "तो 5ला येईल.", ("quantity", "5", "5"))
    assert "पाचला" in _shaped_text(u, caps)


@pytest.mark.parametrize(
    "language,text", [("en-IN", "Your 2nd visit."), ("hi-IN", "आपकी 5वीं किस्त।")]
)
def test_an_ordinal_is_left_as_written(language, text, caps):
    digit = next(c for c in text if c.isdigit())
    u = _marked(language, text, ("quantity", digit, digit))
    plan = make_plan(u, ListenerContext(), 1, caps, "sarvam", "bulbul:v3")
    assert plan.text == text and not plan.spans[0].handled


@pytest.mark.parametrize(
    "kind,surface,value,sizes",
    [
        ("code", "KA 03 ZT 9090", "KA03ZT9090", [4, 2, 4]),
        ("code", "MH 07 QZ 3151", "MH07QZ3151", [4, 2, 4]),
        ("code", "BX-90M-3316", "BX90M3316", [2, 3, 4]),
        ("code", "M H 0 7", "MH07", [2, 2]),
        ("code", "4279", "4279", [2, 2]),
        ("phone", "+91 98765 43210", "919876543210", [2, 3, 3, 4]),
        ("phone", "98765 43210", "9876543210", [3, 3, 4]),
        ("phone", "1800 108 090", "1800108090", [4, 3, 3]),
        ("phone", "1800108090", "1800108090", [4, 3, 3]),
        ("phone", "०८० २२०० ११००", "08022001100", [3, 4, 4]),
    ],
)
def test_groups_follow_the_printed_parts(kind, surface, value, sizes, caps):
    u = _marked("en-IN", f"Use {surface} now.", (kind, surface, value))
    (s,) = make_plan(u, ListenerContext(), 1, caps, "sarvam", "bulbul:v3").spans
    assert s.target.grouping == sizes and len(s.groups) == len(sizes)


@pytest.mark.parametrize("need", [Need.request_pace, Need.span_pace])
def test_a_speed_is_never_written_into_a_free_text_parameter(need):
    style = Capabilities([_working("sarvam", "m", need, "style", ["hi-IN"])])
    for context in CONTEXTS:
        plan = make_plan(CODE, context, 2, style, "sarvam", "m")
        assert not plan.params and not _natives(plan)


def test_next_plan_skips_a_level_that_would_send_the_same_request(caps):
    bare = Utterance(id="u4", language="en-IN", text="Hello there.", spans=[])
    plans = _climb(bare, ListenerContext(), caps, "sarvam", "bulbul:v3")
    assert [p.level for p in plans] == [Level.default]
    # Too fast but heard correctly, and no usable pace control: level 2 adds nothing to level 1.
    history = []
    for level in (Level.default, Level.text):
        plan = make_plan(CODE, ListenerContext(), level, caps, "sarvam", "bulbul:v3")
        history.append(_attempt(history, plan, CODE, correct=True, rate=9.0))
    history[-1].scorecard.spans[0].correct = False
    later = next_plan(CODE, ListenerContext(), history, caps, "sarvam", "bulbul:v3")
    assert later is None or later.level is not Level.native or later.params or _stitched(later)


def _stitched(plan):
    return any(x.lever is Lever.stitch_span for x in plan.levers)


@pytest.mark.parametrize(
    "language,text,surface,value,kind,once",
    [
        ("hi-IN", "वह शाम 5:30 बजे आएगा", "5:30", "17:30", "time", ["शाम", "बज"]),
        ("hi-IN", "शाम 5:00 बजे", "5:00", "17:00", "time", ["शाम", "बजे"]),
        ("mr-IN", "संध्याकाळी 5:00 वाजता या", "5:00", "17:00", "time", ["संध्याकाळी", "वाज"]),
        ("en-IN", "Come at 5:30 in the evening.", "5:30", "17:30", "time", ["in the evening"]),
        ("hi-IN", "500 रुपये दें", "500", "500", "amount", ["रुपये"]),
        ("en-IN", "Pay 500 rupees today.", "500", "500", "amount", ["rupees"]),
    ],
)
def test_words_left_outside_the_span_are_not_said_twice(language, text, surface, value, kind, once, caps):
    said = _shaped_text(_marked(language, text, (kind, surface, value)), caps)
    assert [said.count(word) for word in once] == [1] * len(once), said


def test_no_comma_before_a_marathi_or_gujarati_particle(caps):
    for language, word in [("mr-IN", "वर"), ("mr-IN", "येथे"), ("gu-IN", "પરથી")]:
        u = _marked(language, f"क 4279 {word}.", ("code", "4279", "4279"))
        assert f", {word}" not in _shaped_text(u, caps)
