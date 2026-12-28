"""`when_no_rephrase`: draw the last plan again where the policy has no other, instead of stopping.

Offline: the synthetic voice stands in for a paid vendor (every call is another take), and the recogniser
reads a script. Nothing here says anything about a vendor's or a recogniser's behaviour.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from typer.testing import CliRunner

from voice_ai.adapt import bench_run, loop, realise
from voice_ai.adapt.capabilities import load_capabilities
from voice_ai.adapt.models import (
    Attempt,
    Budget,
    Check,
    CheckTier,
    Lever,
    ListenerContext,
    Plan,
    Scorecard,
    ShapedSpan,
    SpanScore,
    SpanTarget,
    StopReason,
    VendorRef,
)
from voice_ai.audio import read_wav, sha256_file, write_wav
from voice_ai.cache.store import CacheStore
from voice_ai.cli import app
from voice_ai.contracts import CriticalSpan, Utterance
from voice_ai.providers.synthetic import SyntheticProvider
from voice_ai.stt.mock import MockTranscriber

TEXT = "नमस्ते रमा जी, रकम 500 जमा करें।"
U = Utterance(id="r1", language="hi-IN", text=TEXT, spans=[
    CriticalSpan(kind=kind, value=value, char_start=(at := TEXT.index(value)), char_end=at + len(value))
    for kind, value in (("name", "रमा"), ("amount", "500"))
])  # fmt: skip
BOTH, NO_NAME, NO_AMOUNT = (
    "नमस्ते रमा जी रकम पाँच सौ रुपये जमा करें", "नमस्ते जी रकम पाँच सौ रुपये जमा करें", "नमस्ते रमा जी रकम जमा करें"
)
FROM_TEXT = ListenerContext(channel="wideband", slow_pace=True, max_length_ratio=9)


class Vendor(SyntheticProvider):
    """A paid vendor: another take on every call, and a click in the takes named. It returns no word times, or
    with `hurried` times squeezed into 0.3 s, which miss every rate and pause target."""

    name = "sarvam"

    def __init__(self, tmp_path, clicks=(), hurried=False):
        super().__init__(out_dir=tmp_path / "vendor")
        self.hurried, self.clicks, self.texts, self.params = hurried, clicks, [], []

    def synth(self, request):
        self.seed = len(self.texts)
        self.texts.append(request.text)
        self.params.append(request.params)
        result = super().synth(request.model_copy(update={"provider": "synthetic", "model": "synthetic-v1"}))
        if self.seed in self.clicks:
            audio, sr = read_wav(result.audio_path)
            audio[len(audio) // 2] = 0.9
            write_wav(result.audio_path, audio, sr)
        timing = None
        if self.hurried:
            words = result.provider_timing.words
            step = 0.3 / len(words)
            words = [w.model_copy(update={"start": 1 + i * step, "end": 1 + (i + 1) * step})
                     for i, w in enumerate(words)]  # fmt: skip
            timing = result.provider_timing.model_copy(update={"words": words})
        return result.model_copy(update={"provider_timing": timing})


class Hears:
    """Answers each call with the next line of its script; the last line goes on for ever."""

    name, model, simulated = "scripted", "scripted-model", True

    def __init__(self, *heard, cost_inr=0.0):
        self.heard, self.cost_inr, self.audio = heard, cost_inr, []

    def estimate_cost(self, duration_s):
        return self.cost_inr

    def transcribe(self, audio_path, language):
        text = self.heard[min(len(self.audio), len(self.heard) - 1)]
        self.audio.append(sha256_file(audio_path))
        answer = MockTranscriber(text).transcribe(audio_path, language)
        return answer.model_copy(update={"cost_inr": self.cost_inr})


@pytest.fixture
def vendor(tmp_path, monkeypatch):
    def install(clicks=()):
        made = Vendor(tmp_path, clicks)
        monkeypatch.setattr(realise, "_provider", lambda name, out_dir: made)
        return made

    return install


def run(tmp_path, ears, when="redraw", max_attempts=4, **kw):
    budget = Budget(max_attempts=max_attempts, max_cost_inr=99)
    kw = {"budget": budget, "max_level": loop.Level.text, "style": "v1"} | kw
    return loop.adapt(
        U, FROM_TEXT, provider="sarvam", model="bulbul:v3", caps=load_capabilities(), recogniser=ears,
        out_dir=tmp_path / "out", store=CacheStore(tmp_path / "cache", "record"), when_no_rephrase=when, **kw,
    ).trace


def shape(trace):
    return [(int(a.plan.level), a.draw) for a in trace.attempts]


# ---------------------------------------------------------------- the default

# The sha256 of the case below under loop.py as it was before the switch existed.
BEFORE = "032191f0a340c37da5d44a5e8cb67e770deecb242f820aecc3b8f9cc33eed0f5"


def fixed_case(tmp_path, monkeypatch, **kw) -> str:
    """The trace's JSON for one small case in which nothing is measured: a name missed at level 1."""

    def plan(utterance, context, level, caps=None, **_):
        target = SpanTarget(kind="name", language="hi-IN", rate_unit="syllables_s", max_rate=4)
        span = ShapedSpan(span_index=0, char_start=7, char_end=10, units=2, target=target)
        return Plan(level=level, text=TEXT, spans=[span])

    def make(plan, utterance, *, attempt_index, out_dir, draw=0, **_):
        path = out_dir / f"a{attempt_index}.wav"
        write_wav(path, np.sin(np.arange(16000) / 6).astype(np.float32) * 0.3, 16000)
        attempt = Attempt(index=attempt_index, plan=plan, audio_path=path, duration_s=1.0, cost_inr=0.5,
                          draw=draw)  # fmt: skip
        return attempt, None, []

    def score(attempt, utterance, context, timing, baseline, ears, seed, force=False):
        heard = ears is not None
        checks = [Check(name="clicks", passed=True, tier=CheckTier.signal)]
        if heard:
            checks.append(Check(name="span_match", passed=False, tier=CheckTier.recogniser, span_index=0))
        spans = [SpanScore(span_index=0, kind="name", correct=False if heard else None)]
        return Scorecard(checks=checks, spans=spans, duration_s=1.0, length_ratio=1.0,
                         recogniser="scripted" if heard else None)  # fmt: skip

    monkeypatch.setattr(loop, "_make_plan", plan)
    monkeypatch.setattr(loop, "_next_plan", lambda *a, **kw: None)
    monkeypatch.setattr(loop, "_realise", make)
    monkeypatch.setattr(loop, "evaluate", score)
    trace = loop.adapt(U, FROM_TEXT, provider="synthetic", model="synthetic-v1", caps=None,
                       recogniser=Hears(""), out_dir=tmp_path, on_readback_miss="rephrase",
                       style="v1", **kw).trace  # fmt: skip
    return trace.model_dump_json().replace(str(tmp_path), "<tmp>")


def test_the_default_trace_is_byte_identical_to_the_one_before_the_switch(tmp_path, monkeypatch):
    text = fixed_case(tmp_path, monkeypatch)
    assert hashlib.sha256(text.encode()).hexdigest() == BEFORE
    assert fixed_case(tmp_path, monkeypatch, when_no_rephrase="stop") == text
    assert fixed_case(tmp_path, monkeypatch, when_no_rephrase="redraw") != text


def test_by_default_a_missed_name_still_stops_the_loop(tmp_path, vendor):
    vendor()
    trace = run(tmp_path, Hears(NO_NAME), when="stop")
    assert shape(trace) == [(0, 0), (1, 0)]
    assert trace.stop_reason is StopReason.no_more_alternatives and loop.redraws(trace) == {}


def test_another_value_of_the_setting_is_refused(tmp_path):
    with pytest.raises(ValueError, match="when_no_rephrase"):
        run(tmp_path, Hears(BOTH), when="again")
    with pytest.raises(ValueError, match="when_no_rephrase"):
        bench(tmp_path, Hears(BOTH), when_no_rephrase="again")


# ---------------------------------------------------------------- a miss with no other wording


def test_a_missed_name_is_drawn_again_until_the_read_back_passes(tmp_path, vendor):
    voice, ears = vendor(), Hears(NO_NAME, NO_NAME, BOTH)
    trace = run(tmp_path, ears, max_attempts=9)
    assert shape(trace) == [(0, 0), (1, 0), (1, 1), (1, 2)]
    assert trace.stop_reason is StopReason.passed and trace.chosen == 3
    assert loop.redraws(trace) == {2: "redraw_no_rephrase", 3: "redraw_no_rephrase"}
    first, *again = trace.attempts[1:]
    assert all(a.plan == first.plan and a.request_hashes == first.request_hashes for a in again)
    assert len(voice.texts) == 4 and len(set(ears.audio)) == 3  # new vendor takes, and new audio each time

    cached = run(tmp_path, Hears(NO_NAME, NO_NAME, BOTH), max_attempts=9)
    assert len(voice.texts) == 4 and shape(cached) == shape(trace)  # a rerun pays for nothing


def test_a_name_never_heard_ends_at_the_attempt_budget_and_ties_go_to_the_first(tmp_path, vendor):
    vendor()
    trace = run(tmp_path, Hears(NO_NAME))
    assert shape(trace) == [(0, 0), (1, 0), (1, 1), (1, 2)]
    assert trace.stop_reason is StopReason.max_attempts and trace.chosen == 1


def test_the_plain_reading_is_still_chosen_only_when_more_was_heard_in_it(tmp_path, vendor):
    vendor()
    trace = run(tmp_path, Hears(NO_NAME, NO_NAME, NO_NAME, BOTH))  # the last answer is for level 0
    assert trace.stop_reason is StopReason.max_attempts and trace.chosen == 0


# ---------------------------------------------------------------- a miss with another wording


def test_a_missed_amount_is_rephrased_not_redrawn(tmp_path, vendor):
    voice = vendor()
    trace = run(tmp_path, Hears(NO_AMOUNT, BOTH))
    assert shape(trace) == [(0, 0), (1, 0), (1, 0)] and loop.redraws(trace) == {}
    assert [s.form for s in trace.attempts[2].plan.spans] == [0, 1]
    assert len(set(voice.texts)) == 3 and trace.stop_reason is StopReason.passed


def test_with_a_name_and_an_amount_missed_the_amount_is_rephrased_then_the_new_text_redrawn(tmp_path, vendor):
    voice = vendor()
    trace = run(tmp_path, Hears("कुछ नहीं", NO_NAME, BOTH))
    assert shape(trace) == [(0, 0), (1, 0), (1, 0), (1, 1)]
    assert [s.form for s in trace.attempts[2].plan.spans] == [0, 1]
    assert voice.texts[3] == voice.texts[2] != voice.texts[1]
    assert loop.redraws(trace) == {3: "redraw_no_rephrase"}


# ---------------------------------------------------------------- budgets


def test_the_cost_cap_holds_over_redraws(tmp_path, vendor):
    vendor()
    free = run(tmp_path / "free", Hears(NO_NAME, cost_inr=0.4), max_attempts=9)
    spent = [sum(a.total_cost_inr for a in free.attempts[: i + 1]) for i in range(len(free.attempts))]
    cap = spent[2] + 0.01  # room for one redraw, not for two
    vendor()
    trace = run(tmp_path / "capped", Hears(NO_NAME, cost_inr=0.4),
                budget=Budget(max_attempts=9, max_cost_inr=cap))  # fmt: skip
    assert trace.stop_reason is StopReason.max_cost and shape(trace) == [(0, 0), (1, 0), (1, 1)]
    assert sum(a.total_cost_inr for a in trace.attempts) <= cap


# ---------------------------------------------------------------- the benchmark, words only


def bench(tmp_path, ears, **kw):
    out = bench_run.run_bench(
        [U], [VendorRef(provider="sarvam", model="bulbul:v3")], ["wideband"], ["adaptive"], ears, None,
        tmp_path / "bench", budget=Budget(max_attempts=3, max_cost_inr=99), adaptive_start=loop.Level.text,
        length_cap=9.0, text_only=True, store=CacheStore(tmp_path / "cache", "record"), **kw,
    )
    lines = [json.loads(x) for x in (out / "traces.jsonl").read_text("utf-8").splitlines()]
    return out, {x["condition"]: x for x in lines}


def test_a_click_in_a_text_only_run_is_redrawn_and_the_run_s_own_check_passes(tmp_path, vendor):
    voice = vendor(clicks={1, 2})  # takes 0 (level 0), 1 and 2 (level 1), 3 (level 1, clean)
    out, lines = bench(tmp_path, Hears(BOTH), when_no_rephrase="redraw")
    adaptive = lines["adaptive"]
    assert adaptive["redraws"] == {"2": "redraw_signal_gate", "3": "redraw_signal_gate"}
    assert adaptive["when_no_rephrase"] == "redraw" and "redraws" not in lines["level0"]
    trace = adaptive["trace"]
    assert (trace["stop_reason"], trace["chosen"]) == ("passed", 3)
    assert [a["draw"] for a in trace["attempts"]] == [0, 0, 1, 2]
    assert bench_run.delivery_levers(out) == [] and not any(voice.params)
    text = {"spoken_forms", "grouping", "punctuation", Lever.rephrase.value}
    assert {u["lever"] for a in trace["attempts"] for u in a["plan"]["levers"]} <= text
    assert max(a["plan"]["level"] for a in trace["attempts"]) == 1
    assert bench_run.load_meta(out)["when_no_rephrase"] == "redraw"
    with pytest.raises(ValueError, match="when_no_rephrase"):  # one folder, one setting
        bench(tmp_path, Hears(BOTH))


def test_by_default_a_click_in_a_text_only_run_stops_it_and_the_line_has_no_new_field(tmp_path, vendor):
    vendor(clicks={1})
    out, lines = bench(tmp_path, Hears(BOTH))
    assert [a["draw"] for a in lines["adaptive"]["trace"]["attempts"]] == [0, 0]
    assert lines["adaptive"]["trace"]["stop_reason"] == "no_more_levers"
    assert not {"redraws", "when_no_rephrase"} & set(lines["adaptive"])
    assert bench_run.load_meta(out)["when_no_rephrase"] == "stop"


@pytest.mark.parametrize("text_only, clicks, draws", [
    (True, (), [0]),  # a missed rate or pause is reported, and the clip passes
    (True, (1,), [0, 1]),  # a click is still drawn again
    (False, (), [0, 1, 2]),  # what the words-only run prevents
])  # fmt: skip
def test_in_a_words_only_run_timing_fails_no_attempt_of_either_arm(
    tmp_path, monkeypatch, text_only, clicks, draws
):
    voice = Vendor(tmp_path, clicks, hurried=True)
    monkeypatch.setattr(realise, "_provider", lambda name, out_dir: voice)
    out = bench_run.run_bench(
        [U], [VendorRef(provider="elevenlabs", model="eleven_v4")], ["phone"], ["redraw", "adaptive"],
        Hears(BOTH), None, tmp_path / "bench", budget=Budget(max_attempts=3, max_cost_inr=99),
        adaptive_start=loop.Level.text, length_cap=9.0, text_only=text_only,
        store=CacheStore(tmp_path / "cache", "record"), when_no_rephrase="redraw",
    )
    assert bench_run.load_meta(out)["timing_gates"] is not text_only
    lines = [json.loads(x) for x in (out / "traces.jsonl").read_text("utf-8").splitlines()]
    traces = {x["condition"]: x["trace"] for x in lines}
    assert [a["draw"] for a in traces["redraw"]["attempts"]] == draws
    for arm in ("redraw", "adaptive") if text_only else ():
        timed = [c for a in traces[arm]["attempts"] if a["scorecard"] for c in a["scorecard"]["checks"]
                 if c["tier"] == CheckTier.timing]  # fmt: skip
        assert any(c["name"] == "rate" and not c["passed"] for c in timed)  # measured, and missed
        assert not any(c["gate"] for c in timed) and traces[arm]["stop_reason"] == "passed"
    if text_only:
        assert [a["draw"] for a in traces["adaptive"]["attempts"]] == [0, *draws]


def test_the_cli_passes_the_option_on(tmp_path, monkeypatch):
    monkeypatch.setenv("KIT_CACHE_MODE", "replay")
    seen = {}
    monkeypatch.setattr(bench_run, "run_bench", lambda *a, **kw: seen.update(kw))
    args = ["bench", "run", "-o", str(tmp_path), "--n", "1"]
    for extra, want in (([], "stop"), (["--when-no-rephrase", "redraw"], "redraw")):
        done = CliRunner().invoke(app, args + extra)
        assert done.exit_code == 0 and seen["when_no_rephrase"] == want, done.output
