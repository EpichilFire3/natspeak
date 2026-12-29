"""The `style` option: v1, nothing changes; v2, pauses, gaps and pieces follow the listener's notes; v3, the
default, is natural speech, whose wordings are in tests/text/test_natural_speech.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from natspeak.adapt.capabilities import load_capabilities
from natspeak.adapt.models import (
    Attempt,
    Level,
    Lever,
    ListenerContext,
    Plan,
    Scorecard,
    SpanScore,
)
from natspeak.adapt.policy import make_plan, next_plan
from natspeak.adapt.realise import _pieces
from natspeak.bench.data import LANGUAGES, load
from natspeak.contracts import CriticalSpan, Utterance

FLASH = ("sarvam", "bulbul:v4-flash")
RUNS = Path(__file__).resolve().parents[2] / "out" / "bench"


@pytest.fixture(scope="module")
def caps():
    return load_capabilities()


def _marked(language, text, *spans):
    marked, pos = [], 0
    for kind, surface, value in spans:
        a = text.index(surface, pos)
        pos = a + len(surface)
        marked.append(CriticalSpan(kind=kind, char_start=a, char_end=pos, value=value))
    return Utterance(id="s1", language=language, text=text, spans=marked)


def _cut(plan):
    uses = {u.span_index: u for u in plan.levers if u.lever is Lever.stitch_span}
    return [plan.text[p.char_start : p.char_end] for p in _pieces(plan, uses)]


@pytest.mark.parametrize("run, lines", [
    ("test-sarvam", 120), ("test-sarvam-v4flash", 120), ("test-eleven-v4", 120), ("test-eleven-v3", 40),
])  # fmt: skip
def test_the_benchmark_texts_in_style_v1_are_the_stored_ones(caps, run, lines):
    """The benchmark names style v1, so these runs replay from the cache: the plan of level 1, and every text
    the adaptive arm sent, are rebuilt and compared with what the run recorded."""
    path = RUNS / run / "traces.jsonl"
    if not path.exists():
        pytest.skip(f"{path} is not here")
    items = {u.id: u for lang in LANGUAGES for u in load(lang)}
    same = {"level1": 0, "adaptive": 0}
    for line in path.read_text("utf-8").splitlines():
        row = json.loads(line)
        if row["condition"] not in same:
            continue
        u, context = items[row["utterance_id"]], ListenerContext(**row["trace"]["context"])
        vendor = (caps, row["provider"], row["model"])
        plans = [a["plan"] for a in row["trace"]["attempts"]]
        if row["condition"] == "level1":
            plan = make_plan(u, context, 1, *vendor, style="v1")
            now = json.loads(plan.model_dump_json())
            assert {**now, "predicted_duration_s": None} == {**plans[0], "predicted_duration_s": None}
        else:
            assert plans[0]["text"] == make_plan(u, context, 0, *vendor, style="v1").text
            for stored in plans[1:]:
                forms = {s["span_index"]: s.get("form", 0) for s in stored["spans"]}
                assert make_plan(u, context, 1, *vendor, forms=forms, style="v1").text == stored["text"]
        same[row["condition"]] += 1
    assert same == {"level1": lines, "adaptive": lines}


def test_style_is_written_only_when_it_is_not_v1(caps):
    u = _marked("en-IN", "Your code is AB1234.", ("code", "AB1234", "AB1234"))
    old, new = (make_plan(u, ListenerContext(), 1, caps, *FLASH, style=s) for s in ("v1", "v2"))
    assert "style" not in old.model_dump() and '"style"' not in old.model_dump_json()
    assert Plan.model_validate(new.model_dump(mode="json")) == new
    assert new.style == "v2"


def test_a_pause_before_and_after_a_code_with_no_comma_in_the_source(caps):
    u = _marked("hi-IN", "संदर्भ REF66129 साथ लाएँ, फिर 98267 41395 पर कॉल करें।",
                ("code", "REF66129", "REF66129"), ("phone", "98267 41395", "9826741395"))  # fmt: skip
    plan = make_plan(u, ListenerContext(), 1, caps, *FLASH, style="v2")
    text = " ".join(plan.text.split())
    assert text == ("संदर्भ, R E F, छह छह एक, दो नौ, साथ लाएँ, फिर, नौ आठ दो छह सात, "
                    "चार एक तीन नौ पाँच, पर कॉल करें।")  # fmt: skip
    assert all(s.target.pause_before_ms and s.target.pause_after_ms for s in plan.spans)


def test_a_small_last_word_stays_with_the_code(caps):
    u = _marked("hi-IN", "आपका पिन 4554 है, इसे याद रखें।", ("code", "4554", "4554"))
    plan = make_plan(u, ListenerContext(), 2, caps, *FLASH, style="v2")
    assert _cut(plan) == ["आपका पिन,", "चार पाँच पाँच चार है,", "इसे याद रखें।"]


def test_a_quantity_is_not_cut_from_its_unit(caps):
    u = _marked("hi-IN", "सफ़र में 4.5 घंटे लगेंगे।", ("quantity", "4.5", "4.5"))
    new = make_plan(u, ListenerContext(), 2, caps, *FLASH, style="v2")
    assert _cut(new) == ["सफ़र में,", "साढ़े चार घंटे लगेंगे।"]
    old = make_plan(u, ListenerContext(), 2, caps, *FLASH, style="v1")
    assert _cut(old) == ["सफ़र में,", "चार दशमलव पाँच", "घंटे लगेंगे।"]


def test_rupees_and_paise_have_a_group_pause_target(caps):
    u = _marked("gu-IN", "તમારું બિલ ₹2,197.25 આવ્યું છે.", ("amount", "₹2,197.25", "2197.25"))
    span = make_plan(u, ListenerContext(), 1, caps, *FLASH, style="v2").spans[0]
    assert len(span.groups) == 2 and span.target.group_pause_ms == span.target.pause_before_ms > 0


def test_a_rephrase_keeps_the_written_gaps(caps):
    u = _marked("en-IN", "Your reference is KE-2F2L-0077.", ("code", "KE-2F2L-0077", "KE2F2L0077"))
    context = ListenerContext()
    history, texts = [], []
    plan = make_plan(u, context, 1, caps, *FLASH, style="v2")
    while plan is not None:
        ends, at = set(), 0
        for n in plan.spans[0].target.grouping:
            at += n
            ends.add(at)
        assert {2, 6, 10} <= ends and plan.style == "v2" and plan.level is Level.text
        texts.append(plan.text)
        card = Scorecard.model_construct(
            checks=[], spans=[SpanScore(span_index=0, kind="code", correct=False)], duration_s=1.0,
            length_ratio=1.0, recogniser="mock",
        )  # fmt: skip
        tried = Attempt(index=len(history), plan=plan, audio_path="a.wav", duration_s=60.0)
        history.append(tried.model_copy(update={"scorecard": card}))
        plan = next_plan(u, context, history, caps, *FLASH, style="v2")
    assert len(texts) == len(set(texts)) == 2


def test_a_measured_rate_sets_the_speed(caps):
    text = "For any change to your delivery slot, please call us on 94837 16052 before noon tomorrow."
    u = _marked("en-IN", text, ("phone", "94837 16052", "9483716052"))
    speeds = []
    for rates in (None, {0: 2.5}, {0: 3.4}, {0: 9.0}):
        plan = make_plan(u, ListenerContext(), 2, caps, *FLASH, style="v2", rates=rates)
        speeds.append(next(x.value for x in plan.levers if x.lever is Lever.stitch_span))
    assert speeds == [0.83, None, 0.74, 0.7]


# ---------------------------------------------------------------- style v3, natural speech


def _v3(u, caps, level=1, **kw):
    return make_plan(u, ListenerContext(), level, caps, *FLASH, style="v3", **kw)


def test_v3_repeats_every_phone_and_code_after_its_sentence(caps):
    u = _marked("en-IN", "Code AB-12 or call 98765 43210 by 6:30 PM. Pay ₹1.5 lakh.",
                ("code", "AB-12", "AB12"), ("phone", "98765 43210", "9876543210"),
                ("time", "6:30 PM", "18:30"), ("amount", "₹1.5 lakh", "150000"))  # fmt: skip
    plan = _v3(u, caps)
    text = " ".join(plan.text.split())
    assert text == (
        "Code, A B dash, one two, or call, nine eight seven six five, four three two one zero, by, "
        "six thirty in the evening. I repeat, A B dash, one two. I repeat, nine eight seven six five, "
        "four three two one zero. Pay, one and a half lakh rupees."
    )
    assert Plan.model_validate_json(plan.model_dump_json()) == plan and plan.style == "v3"
    said = [" ".join(plan.text[s.char_start : s.char_end].split()) for s in plan.spans]
    assert said[1] == "nine eight seven six five, four three two one zero"
    assert said[3] == "one and a half lakh rupees"
    assert "I repeat" not in _v3(u, caps, style_options={"repeat": False}).text


def test_v3_does_not_say_a_value_three_times(caps):
    u = _marked("hi-IN", "कोड 4554 है।", ("code", "4554", "4554"))
    assert _v3(u, caps).text.count("चार पाँच पाँच चार") == 2
    assert _v3(u, caps, say_twice=0).text.count("चार पाँच पाँच चार") == 2


@pytest.mark.parametrize("text, mark, want", [
    # the text says the currency, the magnitude, PM or बजे beside the marked value: said once
    ("₹3.45 लाख दें", ("amount", "3.45", "345000"), "तीन लाख पैंतालीस हज़ार रुपये, दें"),
    ("₹500/- दें", ("amount", "500", "500"), "पाँच सौ रुपये, दें"),
    ("500 रुपयों का बिल", ("amount", "500", "500"), "पाँच सौ रुपयों का बिल"),
    ("3.45 लाख लोग", ("quantity", "3.45", "345000"), "तीन लाख पैंतालीस हज़ार लोग"),
    ("7.5% छूट", ("quantity", "7.5", "7.5"), "साढ़े सात प्रतिशत छूट"),
    ("शाम को 6:45 PM आएँ", ("time", "6:45", "18:45"), "शाम छह बजकर पैंतालीस मिनट, आएँ"),
    ("शाम 4:05 बजे आएँ", ("time", "4:05", "16:05"), "दोपहर चार बजकर पाँच मिनट पर, आएँ"),
])  # fmt: skip
def test_v3_says_what_stands_beside_a_value_once(caps, text, mark, want):
    assert _v3(_marked("hi-IN", text, mark), caps).text == want


def test_v3_two_quantities_with_a_slash_are_a_by_b(caps):
    u = _marked("en-IN", "Flat 12/3 is yours.", ("quantity", "12", "12"), ("quantity", "3", "3"))
    assert "twelve by three" in _v3(u, caps).text


@pytest.mark.parametrize("language", LANGUAGES)
def test_v3_has_no_latin_am_or_pm_and_no_double_in_any_form(caps, language):
    u = _marked(language, "6:45 PM 98440 01177.", ("time", "6:45 PM", "18:45"),
                ("phone", "98440 01177", "9844001177"))  # fmt: skip
    for n in range(4):
        text = _v3(u, caps, forms={0: n, 1: n}).text
        assert "PM" not in text and "double" not in text


def test_v3_rephrases_a_miss_with_its_options(caps):
    u = _marked("hi-IN", "समय 6:45 PM है।", ("time", "6:45 PM", "18:45"))
    how = {"style": "v3", "style_options": {"clock": "colloquial"}}
    plan = make_plan(u, ListenerContext(), 1, caps, *FLASH, **how)
    assert "पौने सात" in plan.text
    card = Scorecard.model_construct(
        checks=[], spans=[SpanScore(span_index=0, kind="time", correct=False)], duration_s=1.0,
        length_ratio=1.0, recogniser="mock",
    )  # fmt: skip
    tried = Attempt(index=0, plan=plan, audio_path="a.wav", duration_s=60.0)
    later = next_plan(
        u, ListenerContext(), [tried.model_copy(update={"scorecard": card})], caps, *FLASH, **how
    )
    assert "छह बजकर पैंतालीस मिनट" in later.text and later.style == "v3"


def test_options_are_for_v3_only(caps):
    u = _marked("en-IN", "Code 4554.", ("code", "4554", "4554"))
    with pytest.raises(ValueError, match="takes no options"):
        make_plan(u, ListenerContext(), 1, caps, *FLASH, style="v2", style_options={"repeat": False})


def test_the_loop_passes_the_options_on(caps, tmp_path):
    from natspeak.adapt.loop import adapt
    from natspeak.adapt.sim import MockRecogniser

    u = _marked("en-IN", "Your code is 4554. Thanks.", ("code", "4554", "4554"))
    context = ListenerContext(slow_pace=True, max_length_ratio=3.0)  # starts at level 1
    for repeat, times in ((True, 2), (False, 1)):
        done = adapt(u, context, provider="synthetic", model="synthetic-v1", caps=caps, style="v3",
                     style_options={"repeat": repeat}, recogniser=MockRecogniser("mock", seed=0),
                     out_dir=tmp_path / str(repeat))  # fmt: skip
        assert done.trace.attempts[1].plan.text.count("four five five four") == times


def test_v3_half_a_range_marked_or_missed(caps):
    text = "Pay ₹1-2 lakh now."
    both = [("amount", "₹1", "100000"), ("amount", "2 lakh", "200000")]
    u = _marked("en-IN", text, *both)
    assert _v3(u, caps).text == "Pay, one to two lakh rupees, now."
    assert _v3(u, caps, forms={0: 1}).text == "Pay, one lakh to two lakh rupees, now."  # after a miss
    assert _v3(_marked("en-IN", text, ("amount", "₹1", "1"), both[1]), caps).text == _v3(u, caps).text
    assert "one to" not in _v3(_marked("en-IN", text, both[1]), caps).text  # the other number is not marked
    old = make_plan(u, ListenerContext(), 1, caps, *FLASH, style="v1").text
    assert " to " not in old
