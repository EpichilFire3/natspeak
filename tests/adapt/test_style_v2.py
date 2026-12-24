"""The `style` option: off, nothing changes; on, pauses, gaps and pieces follow the listener's notes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voice_ai.adapt.capabilities import load_capabilities
from voice_ai.adapt.models import (
    Attempt,
    Level,
    Lever,
    ListenerContext,
    Plan,
    Scorecard,
    SpanScore,
)
from voice_ai.adapt.policy import make_plan, next_plan
from voice_ai.adapt.realise import _pieces
from voice_ai.bench.data import LANGUAGES, load
from voice_ai.contracts import CriticalSpan, Utterance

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


@pytest.mark.parametrize("run", ["test-sarvam-v4flash", "test-sarvam"])
def test_with_the_option_off_the_benchmark_texts_are_the_stored_ones(caps, run):
    path = RUNS / run / "traces.jsonl"
    if not path.exists():
        pytest.skip(f"{path} is not here")
    items = {u.id: u for lang in LANGUAGES for u in load(lang)}
    same = 0
    for line in path.read_text("utf-8").splitlines():
        row = json.loads(line)
        if row["condition"] != "level1":
            continue
        context = ListenerContext(**row["trace"]["context"])
        plan = make_plan(items[row["utterance_id"]], context, 1, caps, row["provider"], row["model"])
        stored = row["trace"]["attempts"][0]["plan"]
        assert plan.text == stored["text"]
        now = json.loads(plan.model_dump_json())
        assert {**now, "predicted_duration_s": None} == {**stored, "predicted_duration_s": None}
        same += 1
    assert same == 120


def test_style_is_written_only_when_it_is_not_the_default(caps):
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
    old = make_plan(u, ListenerContext(), 2, caps, *FLASH)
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
