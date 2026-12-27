"""Plan expansion, the verdict rules on made-up outcomes, and the full probe offline."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from voice_ai.adapt.models import CapabilityRow, Need
from voice_ai.analysis.measures import f0_track, find_pauses, measure_clip
from voice_ai.analysis.probe import (
    Outcome,
    ProbeCall,
    StudyGuard,
    StudyVendor,
    Sweep,
    Target,
    boundary_index,
    capability_rows,
    change,
    collect,
    expand_plan,
    f0_join_jump,
    judge,
    load_plan,
    mark_cut_off,
    noise_sd,
    ordered_calls,
    pace_factors,
    pace_verdict,
    punct_pauses,
    run_probe,
    write_results,
)
from voice_ai.audio import write_wav
from voice_ai.cache.store import CacheStore
from voice_ai.contracts import (
    ProbeRow,
    SynthRequest,
    SynthResult,
    SynthStatus,
    TestItem,
    Timing,
    Verdict,
    WordSpan,
)
from voice_ai.cost.guard import CostGuard, OverBudget
from voice_ai.providers.registry import get_provider

PLAN = Path(__file__).parents[2] / "config" / "probe_plan.yaml"


OPENINGS = ["नमस्ते दोस्तों", "सुनो भाई", "अरे वाह"]  # distinct texts, as equal ones share a cache entry


def item(i, sweep=True, text=None):
    text = text or f"{OPENINGS[i % 3]}, आज मौसम बहुत अच्छा है।"
    return TestItem(id=f"t{i}", language="hi-IN", register="narration", punctuated=text,
                    unpunctuated="नमस्ते दोस्तों आज मौसम बहुत अच्छा है", in_sweep_subset=sweep)


ITEMS = [item(i) for i in range(3)] + [item(9, sweep=False, text="क्या आप कल आएंगे?")]


# --- the plan ---------------------------------------------------------------------------------------


def test_plan_covers_the_brief():
    plan = load_plan(PLAN)
    calls = expand_plan(plan, ITEMS)
    assert {(c.request.provider, c.request.model) for c in calls} == {
        ("sarvam", "bulbul:v3"), ("sarvam", "bulbul:v4-flash"),
        ("elevenlabs", "eleven_v3"),
    }
    sent = {(c.request.provider, p, v) for c in calls for p, v in c.request.params.items()}
    assert {("sarvam", "pitch", v) for v in (-0.5, 0, 0.5)} <= sent
    assert {("sarvam", "pace", v) for v in (0.75, 1.25)} <= sent
    assert {("elevenlabs", "speed", v) for v in (0.8, 1.2)} <= sent
    assert {("sarvam", "loudness", v) for v in (0.5, 1.5)} <= sent


def test_expansion_counts_and_repeats():
    plan = load_plan(PLAN).restricted_to("elevenlabs")
    calls = expand_plan(plan, ITEMS)
    defaults = [c for c in calls if c.param is None and not c.repeat]
    repeats = [c for c in calls if c.repeat]
    assert len(defaults) == 4  # every item
    assert len(repeats) == 2 * 3  # two more runs of the sweep items
    assert len(calls) == 4 + 6 + 2 * 3
    assert all(c.request.params == {} for c in repeats)  # nothing about repeats reaches the vendor


def test_unknown_provider_gets_default_settings_only():
    calls = expand_plan(load_plan(PLAN).restricted_to("mock", ["mock-v1"]), ITEMS)
    assert {c.request.model for c in calls} == {"mock-v1"}
    assert all(c.param is None for c in calls)


def test_dry_run_counts_what_the_adapters_bill(tmp_path):
    from voice_ai.providers.registry import get_provider

    summary = run_probe(PLAN, tmp_path, dry_run=True, items=ITEMS)
    for name in ("sarvam", "elevenlabs"):
        calls = [c.request for c in expand_plan(load_plan(PLAN), ITEMS) if c.request.provider == name]
        price = get_provider(name).estimate_cost
        assert summary.chars[name] == sum(len(r.text) for r in calls) > 0
        assert summary.cost_inr[name] == pytest.approx(sum(price(r) for r in calls))


def test_dry_run_stays_within_the_sarvam_budget(tmp_path):
    summary = run_probe(PLAN, tmp_path / "out", dry_run=True)
    assert 0 < summary.chars["sarvam"] <= 30_000
    assert summary.cost_inr["sarvam"] > 0
    assert "characters" in str(summary)
    assert not (tmp_path / "out").exists()


# --- verdict rules ----------------------------------------------------------------------------------

BASE = {
    "f0_median_hz": 200.0, "rate_syl_s": 5.0, "level_dbfs": -20.0, "pause_total_s": 0.5,
}
TARGET = Target(provider="p", model="m")
PITCH = Sweep(param="pitch", values=[-1, 0, 1], expect="pitch", neutral=0, requested="semitones")
PACE = Sweep(param="pace", values=[0.75, 1.25], expect="rate", neutral=1)


def outcome(i, param=None, value=None, repeat=0, code=None, status=SynthStatus.ok, **measures):
    request = SynthRequest(provider="p", model="m", text="x", params={param: value} if param else {})
    result = SynthResult(request_hash="h", status=status, error_code=code)
    ok = status is SynthStatus.ok
    return Outcome(ProbeCall(request, item(i), param, value, repeat), result,
                   {**BASE, "duration_s": 4 + 0.1 * i, **measures} if ok else {},
                   "" if ok else f"HTTP {code}: no such parameter")


def default_runs(spread=0.0):
    return [outcome(i, repeat=k, f0_median_hz=200 * 2 ** (spread * (k - 1) / 12))
            for i in range(3) for k in range(3)]


def pitched(*steps, n=3):
    """Outcomes for (value, semitones moved)."""
    return [outcome(i, "pitch", v, f0_median_hz=200 * 2 ** (st / 12)) for v, st in steps for i in range(n)]


def refused(code, values=(-1, 0, 1), param="pitch"):
    return [outcome(i, param, v, code=code, status=SynthStatus.rejected) for v in values for i in range(3)]


def test_works():
    j = judge(TARGET, PITCH, default_runs() + pitched((-1, -0.9), (0, 0), (1, 1.1)))
    assert j.verdict is Verdict.works
    assert "-0.90 ±" in j.evidence and "+1.10 ±" in j.evidence and "requested +1.00" in j.evidence


def test_ignored_within_the_minimum_floor():
    j = judge(TARGET, PITCH, default_runs() + pitched((-1, -0.1), (0, 0), (1, 0.1)))
    assert j.verdict is Verdict.ignored


def test_noise_as_large_as_the_request_is_not_ignored():
    steps = pitched((-1, -0.9), (0, 0), (1, 0.9))
    j = judge(TARGET, PITCH, default_runs(spread=1.0) + steps)
    assert j.floor > 1
    assert j.verdict is Verdict.untested and "oo noisy to tell" in j.evidence


def test_ignored_needs_a_run_that_could_see_the_effect():
    small = Sweep(param="pitch", values=[-0.5, 0, 0.5], expect="pitch", neutral=0, requested="semitones")
    flat = [outcome(i, "pitch", v, f0_median_hz=200 * 2 ** (0.2 * (i - 1) / 12))
            for v in small.values for i in range(3)]
    assert judge(TARGET, small, default_runs() + flat).verdict is Verdict.untested
    assert judge(TARGET, small.model_copy(update={"requested": None, "min_effect": 4}),
                 default_runs() + flat).verdict is Verdict.ignored


def test_realistic_noise_never_hides_a_working_parameter():
    rng = np.random.default_rng(0)
    sweep = Sweep(param="pitch", values=[-0.5, 0, 0.5], expect="pitch", neutral=0, min_effect=0.5)

    def clip(i, param=None, value=None, repeat=0, st=0.0):
        return outcome(i, param, value, repeat, f0_median_hz=200 * 2 ** ((st + rng.normal(0, 0.25)) / 12))

    found = []
    for _ in range(100):
        runs = [clip(i, repeat=k) for i in range(10) for k in range(3)]
        found.append(judge(TARGET, sweep, runs + [clip(i, "pitch", v, st=v) for v in sweep.values
                                                  for i in range(10)]).verdict)
    assert Verdict.ignored not in found
    assert found.count(Verdict.works) > 80


@pytest.mark.parametrize("steps", [((-1, 0), (0, 1), (1, 1)), ((-1, -1), (0, 1), (1, 1))])
def test_moving_control_is_not_works(steps):
    j = judge(TARGET, PITCH, default_runs() + pitched(*steps))
    assert j.verdict is Verdict.untested and "control value 0" in j.evidence


BREAK = Sweep(param="break_ms", values=[0, 300, 800], expect="pause", neutral=0, requested="ms",
              against="control")


def breaks(*pauses):
    return [outcome(i, "break_ms", v, pause_total_s=p)
            for v, p in zip(BREAK.values, pauses, strict=True) for i in range(3)]


def test_break_is_judged_against_the_empty_break():
    # Switching to SSML alone shortens the pauses by 0.2 s; the breaks add exactly what they ask for.
    j = judge(TARGET, BREAK, default_runs() + breaks(0.3, 0.6, 1.1))
    assert j.verdict is Verdict.works
    assert "break_ms=300: +0.30" in j.evidence and "break_ms=800: +0.80" in j.evidence
    assert "from break_ms=0" in j.evidence
    # SSML alone adds 0.4 s and the break length does nothing.
    assert judge(TARGET, BREAK, default_runs() + breaks(0.9, 0.9, 0.9)).verdict is Verdict.ignored


def test_control_comparison_needs_a_control():
    with pytest.raises(ValueError, match="neutral value"):
        Sweep(param="break_ms", values=[300], expect="pause", neutral=0, against="control")


@pytest.mark.parametrize("moved", [0, 1])
def test_one_accepted_text_of_three_is_not_enough(moved):
    split = [outcome(i, "pitch", v, code=400, status=SynthStatus.rejected)
             for v in (-1, 0, 1) for i in (1, 2)]
    j = judge(TARGET, PITCH, default_runs() + split + pitched((-1, -moved), (0, 0), (1, moved), n=1))
    assert j.verdict is Verdict.untested
    assert j.evidence.startswith("pitch=-1 was refused for 2 of 3 texts")


def failed(values, items=range(3)):
    return [outcome(i, "pitch", v, code=503, status=SynthStatus.error) for v in values for i in items]


def test_missing_clips_are_counted():
    j = judge(TARGET, PITCH, default_runs() + pitched((-1, -1), (0, 0)) + pitched((1, 1), n=1)
              + failed([1], (1, 2)))
    assert j.verdict is Verdict.works and j.evidence.startswith("Partly: Too few texts could be judged at 1.")
    assert "3 of 3 texts" in j.evidence and "1 of 3 texts, 2 no clip" in j.evidence


def test_refused_control_does_not_block_works():
    j = judge(TARGET, PITCH, default_runs() + pitched((-1, -1), (1, 1)) + refused(400, values=[0]))
    assert j.verdict is Verdict.works and "Too few texts could be judged at 0" in j.evidence


def ten(param=None, value=None, repeat=0, st=0.0, items=range(10)):
    return [outcome(i, param, value, repeat, f0_median_hz=200 * 2 ** ((st + 0.01 * (i % 3)) / 12))
            for i in items]


def test_one_octave_error_does_not_hide_a_working_parameter():
    runs = ten() + ten(repeat=1) + ten(repeat=2)
    runs[-1].measures["f0_median_hz"] *= 2  # in a repeat
    steps = [ten("pitch", v, st=v) for v in (-1, 0, 1)]
    steps[0][3].measures["f0_median_hz"] /= 2  # and in one text of each step
    steps[2][3].measures["f0_median_hz"] *= 2
    assert judge(TARGET, PITCH, runs + sum(steps, [])).verdict is Verdict.works


def test_flat_with_many_refusals_is_mixed():
    steps = [o for v in (-1, 0, 1) for o in ten("pitch", v, items=range(6 if v else 10))]
    split = [outcome(i, "pitch", v, code=400, status=SynthStatus.rejected) for v in (-1, 1)
             for i in range(6, 10)]
    j = judge(TARGET, PITCH, ten() + ten(repeat=1) + steps + split)
    assert j.verdict is Verdict.untested and "Mixed" in j.evidence


def test_no_effect_is_rarely_called_works():
    rng = np.random.default_rng(3)

    def noisy(*args, **kw):
        clips = ten(*args, **kw)
        for o in clips:
            o.measures["f0_median_hz"] *= 2 ** (rng.normal(0, 0.5) / 12)
        return clips

    found = [judge(TARGET, PITCH, noisy() + noisy(repeat=1) + noisy(repeat=2)
                   + noisy("pitch", -1) + noisy("pitch", 0) + noisy("pitch", 1)).verdict
             for _ in range(200)]
    assert found.count(Verdict.works) <= 10


def test_never_ignored_with_a_step_missing():
    flat = pitched((-1, 0), (0, 0))
    assert judge(TARGET, PITCH, default_runs() + flat + failed([1])).verdict is Verdict.untested
    assert judge(TARGET, PITCH, default_runs() + flat + refused(400, values=[1])).verdict is Verdict.untested


def test_refusal_counts_only_for_texts_accepted_by_default():
    runs = [o for o in default_runs() if o.call.item.id != "t1"]
    runs += [outcome(1, repeat=k, code=400, status=SynthStatus.rejected) for k in range(3)]
    again = [outcome(1, "pitch", v, code=400, status=SynthStatus.rejected) for v in (-1, 0, 1)]
    j = judge(TARGET, PITCH, runs + again + failed([-1, 0, 1], (0, 2)))
    assert j.verdict is Verdict.untested and "accepted without it" not in j.evidence


def test_refusal_of_the_neutral_value_alone_is_not_rejected():
    j = judge(TARGET, PITCH, default_runs() + refused(400, values=[0]) + failed([-1, 1]))
    assert j.verdict is Verdict.untested


def test_one_repeated_pair_is_not_enough():
    runs = [outcome(0), outcome(0, repeat=1), outcome(1), outcome(2)]
    j = judge(TARGET, PITCH, runs + pitched((-1, -1), (0, 0), (1, 1)))
    assert j.verdict is Verdict.untested and "Fewer than 2 repeated pairs" in j.evidence


# Truncation, on real audio from the synthetic provider


@pytest.fixture(scope="module")
def spoken(tmp_path_factory):
    from voice_ai.analysis.probe import count_syllables
    from voice_ai.providers.synthetic import SyntheticProvider
    from voice_ai.text.testset import load_testset

    provider = SyntheticProvider(out_dir=tmp_path_factory.mktemp("spoken"))
    chosen = [i for i in load_testset() if i.in_sweep_subset][:6]

    def clips(param=None, value=None, repeat=0, edit=lambda x, sr: x):
        out = []
        for it in chosen:
            request = SynthRequest(provider="p", model="m", text=it.punctuated, language=it.language)
            made = provider.render(request)
            measures = measure_clip(edit(made.audio, made.sr), made.sr, count_syllables(it))
            out.append(Outcome(ProbeCall(request, it, param, value, repeat),
                               SynthResult(request_hash="h"), measures))
        return out

    return clips, clips() + clips(repeat=1)


def test_truncated_clips_do_not_look_faster(spoken):
    clips, runs = spoken
    sweep = Sweep(param="pace", values=[1.25], expect="rate", neutral=1, requested="ratio")
    cut = clips("pace", 1.25, edit=lambda x, sr: x[: int(0.8 * len(x))])
    j = judge(TARGET, sweep, runs + cut)
    assert j.verdict is Verdict.untested and "cut off" in j.evidence


def test_shared_length_limit_is_truncation(spoken):
    clips, runs = spoken

    def slow_then_limited(x, sr):
        y = np.interp(np.arange(0, len(x), 0.75), np.arange(len(x)), x)[: int(11 * sr)]
        y[-int(0.05 * sr):] = 0  # so that only the shared length gives it away
        return y

    sweep = Sweep(param="pace", values=[0.75], expect="rate", neutral=1, requested="ratio")
    j = judge(TARGET, sweep, runs + clips("pace", 0.75, edit=slow_then_limited))
    assert j.verdict is Verdict.untested and "cut off" in j.evidence


def test_faded_cut_is_caught_by_timing_or_declared_unchecked(spoken):
    clips, runs = spoken
    sweep = Sweep(param="pace", values=[1.25], expect="rate", neutral=1, requested="ratio")

    def faded(x, sr):
        y, n = x[: int(0.8 * len(x))].copy(), int(0.05 * sr)
        y[-n:] *= np.linspace(1, 0, n)
        return y

    cut = clips("pace", 1.25, edit=faded)
    assert "Completeness was not checked" in judge(TARGET, sweep, runs + cut).evidence
    for o in cut:
        text = o.call.request.text
        last = WordSpan(text="x", char_start=0, char_end=len(text), start=1, end=2, interpolated=True)
        o.result.provider_timing = Timing(words=[last], source="vendor")
    assert judge(TARGET, sweep, runs + cut).verdict is Verdict.untested


def test_abrupt_endings_everywhere_are_normal():
    everything = default_runs() + pitched((-1, -1), (0, 0), (1, 1))
    for o in everything:
        o.measures["cut_off"] = 1.0
    j = judge(TARGET, PITCH, everything)
    assert j.verdict is Verdict.works and "Warning: most default clips stop in mid-sound" in j.evidence


@pytest.mark.parametrize("end, char_end, cut", [(4.0, 1, False), (4.6, 1, True), (3.0, 0, True)])
def test_vendor_timing_shows_truncation(end, char_end, cut):
    o = outcome(0)
    words = [WordSpan(text="x", char_start=0, char_end=char_end, start=0.1, end=end)]
    o.result.provider_timing = Timing(words=words, source="vendor")
    mark_cut_off([o])
    assert bool(o.cut) is cut


def test_wrong_direction_is_not_works():
    j = judge(TARGET, PITCH, default_runs() + pitched((-1, 1.0), (0, 0), (1, -1.0)))
    assert j.verdict is Verdict.untested
    assert "unexpected direction" in j.evidence and "-1.00 ±" in j.evidence


def test_one_wrong_step_is_not_works():
    j = judge(TARGET, PITCH, default_runs() + pitched((-1, 1.0), (0, 0), (1, 1.0)))
    assert j.verdict is Verdict.untested


def test_partly_works_says_so():
    j = judge(TARGET, PITCH, default_runs() + pitched((-1, 0.0), (0, 0), (1, 1.0)))
    assert j.verdict is Verdict.works
    assert j.evidence.startswith("Partly") and "-1" in j.evidence


def test_rejected():
    j = judge(TARGET, PITCH, default_runs() + refused(400))
    assert j.verdict is Verdict.rejected
    assert "400" in j.evidence and "no such parameter" in j.evidence


def test_rejection_of_the_default_request_is_not_about_the_parameter():
    defaults = [outcome(i, code=400, status=SynthStatus.rejected) for i in range(3)]
    assert judge(TARGET, PITCH, defaults + refused(400)).verdict is Verdict.untested


@pytest.mark.parametrize("code", [401, 402, 403, 429])
def test_account_errors_are_not_rejections(code):
    assert judge(TARGET, PITCH, default_runs() + refused(code)).verdict is Verdict.untested


def test_one_rejected_value_is_reported():
    j = judge(TARGET, PITCH, default_runs() + refused(422, values=[-1]) + pitched((0, 0), (1, 1.0)))
    assert j.verdict is Verdict.works
    assert j.evidence.startswith("pitch=-1 was refused for 3 of 3") and "422" in j.evidence


def test_no_clips_is_untested():
    assert judge(TARGET, PITCH, []).verdict is Verdict.untested
    assert judge(TARGET, PITCH, default_runs()).verdict is Verdict.untested


def test_no_repeats_is_untested():
    single = [o for o in default_runs() if not o.call.repeat]
    j = judge(TARGET, PITCH, single + pitched((-1, -1), (0, 0), (1, 1)))
    assert j.verdict is Verdict.untested
    assert "noise is unknown" in j.evidence and "±" not in j.evidence


def test_rate_falls_back_to_duration():
    runs = [outcome(i, repeat=k, rate_syl_s=math.nan) for i in range(3) for k in range(3)]
    steps = [outcome(i, "pace", v, rate_syl_s=math.nan, duration_s=(4 + 0.1 * i) / v)
             for v in (0.75, 1.25) for i in range(3)]
    j = judge(TARGET, PACE, runs + steps)
    assert j.verdict is Verdict.works and "duration_s" in j.evidence


def test_change_units():
    assert change("pitch", 400, 200) == pytest.approx(12)
    assert change("rate", 6, 5) == pytest.approx(20)
    assert change("level", -14, -20) == pytest.approx(6)
    assert math.isnan(change("pitch", 0, 200))


def test_noise_needs_repeats():
    assert noise_sd("pitch", {"a": [200.0]}) is None
    assert noise_sd("pitch", {"a": [200.0, 200.0]}) is None
    assert noise_sd("pitch", {"a": [200.0, 200.0, 200.0]}) == 0


# --- end to end, offline ----------------------------------------------------------------------------


def test_synthetic_probe(tmp_path):
    summary = run_probe(PLAN, tmp_path, provider_override="synthetic", items=ITEMS,
                        store=CacheStore(tmp_path / "cache", "replay"))
    verdicts = {c["param"]: c["verdict"] for c in json.loads(summary.capabilities_path.read_text())}
    assert verdicts == {"pitch": "works", "pace": "works", "loudness": "ignored"}
    with summary.csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == list(ProbeRow.model_fields)
    up = [r for r in rows if r["param"] == "pitch" and r["value"] == "2.0" and r["measure"] == "f0_median_hz"]
    assert len(up) == 3
    for r in up:
        assert 12 * math.log2(float(r["measured"]) / float(r["baseline"])) == pytest.approx(2, abs=0.1)
    names = {p.name for p in summary.charts}
    assert {"defaults.png", "verdicts.png", "change_pitch.png", "change_loudness.png"} <= names
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in summary.charts)


def test_nothing_cached_is_untested_and_finishes(tmp_path):
    summary = run_probe(PLAN, tmp_path / "out", items=ITEMS, store=CacheStore(tmp_path / "cache", "replay"))
    assert {c.verdict for c in summary.capabilities} == {Verdict.untested}
    assert len(summary.capabilities) == 7
    assert summary.csv_path.exists() and summary.statuses == {"no clip": summary.n_requests}


class FakeVendor:
    """A vendor whose every answer differs a little, and which refuses `pitch`."""

    name, models, adapter_version = "sarvam", ["bulbul:v3"], "test"

    def __init__(self, folder):
        self.folder, self.calls = folder, []

    def estimate_cost(self, req):
        return 0.0

    def synth(self, req):
        self.calls.append(req)
        if "pitch" in req.params:
            return SynthResult(request_hash="", status=SynthStatus.rejected, error_code=400,
                               error_detail="no pitch")
        n = len(self.calls)
        sr, seconds = 16000, (1.2 + 0.002 * (n % 3)) / req.params.get("pace", 1)
        t = np.arange(int(seconds * sr)) / sr
        seconds += 0.2 + len(req.text) / 1000
        path = self.folder / f"{n}.wav"
        tone = 0.2 * np.sign(np.sin(2 * np.pi * 150 * t))
        write_wav(path, np.pad(tone, (0, int(seconds * sr) - len(t))).astype(np.float32), sr)
        return SynthResult(request_hash="", audio_path=path, sample_rate=sr, duration_s=seconds)


def test_repeats_reach_the_vendor_and_then_replay(tmp_path, monkeypatch):
    vendor = FakeVendor(tmp_path)
    monkeypatch.setattr("voice_ai.providers.registry.get_provider", lambda name, **kw: vendor)

    def probe(mode):
        return run_probe(PLAN, tmp_path / "out", provider_override="sarvam", items=ITEMS[:2], charts=False,
                         store=CacheStore(tmp_path / "cache", mode))

    first = probe("record")
    sent = len(vendor.calls)
    assert sent == first.n_requests  # no repeat was answered from the cache
    assert not any(k.startswith("_") for r in vendor.calls for k in r.params)
    ledger = (tmp_path / "cache" / "ledger.jsonl").read_text().splitlines()
    assert len({json.loads(line)["id"] for line in ledger}) == sent
    # One ledger sees the repeats too, so the caps hold
    v3 = {c.param: c.verdict for c in first.capabilities if c.model == "bulbul:v3"}
    assert v3 == {"pitch": Verdict.rejected, "pace": Verdict.works, "loudness": Verdict.ignored}

    again = probe("replay")
    assert len(vendor.calls) == sent
    assert again.capabilities == first.capabilities


# --- measures against the synthetic provider's ground truth -----------------------------------------


@pytest.mark.parametrize("text", [
    "नमस्ते दोस्तों, आज मौसम बहुत अच्छा है। चलो बाहर घूमने चलते हैं।",
    "बाजारातून भाजी, फळं, दूध आणि पाव घेऊन ये.",
    "क्या तुम कल शाम को मेरे साथ चलोगे?",
])
def test_measures_recover_synthetic_truth(text):
    from voice_ai.providers.synthetic import SyntheticProvider

    made = SyntheticProvider().render(SynthRequest(provider="synthetic", model="synthetic-v1", text=text))
    truth = [(a, b) for a, b in made.pauses if b - a >= 0.15]
    found = find_pauses(made.audio, made.sr)
    assert len(found) == len(truth)
    assert np.allclose(found, truth, atol=0.02) if truth else found == []

    times, hz = f0_track(made.audio, made.sr)
    voiced = hz > 0
    true_hz = made.f0[np.minimum((times * made.sr).astype(int), len(made.f0) - 1)]
    cents = 1200 * np.abs(np.log2(hz[voiced] / true_hz[voiced]))
    assert np.median(cents) < 10 and np.mean(cents > 600) == 0

    rise = measure_clip(made.audio, made.sr)["final_rise_st"]
    assert rise > 3 if text.endswith("?") else rise < 1


# --- the live study, run on the synthetic voice -------------------------------------------------------


def _study(**vendor):
    study = load_plan(PLAN).study
    fields = {"provider": "synthetic", "model": "synthetic-v1", "pace_param": "pace",
              "pace_values": [0.75, 1.25], "pace_sentences": 1, "punct_sentences": {"hi-IN": 1},
              "value_sentences": 1, "repeat_sentences": 1, "repeat_takes": 1}
    return study.model_copy(update={"vendors": [StudyVendor(**{**fields, **vendor})]})


def test_study_calls_are_ordered_so_a_cap_cuts_the_least_important():
    study = _study(context=True, seed_sentences=1)
    calls = ordered_calls(study, "synthetic")
    sections = [c.section for c in calls if not c.take and c.section != "seed"]
    assert sections == sorted(sections, key=["pace", "punct", "value", "join"].index)
    assert all(c.section in ("pace", "seed", "join") for c in calls[-3:])
    assert ordered_calls(study, "synthetic", limit=3) == calls[:3]
    punct = {c.variant: c.request.text for c in calls if c.section == "punct"}
    assert punct["stop"].count("।") == 2 and "\n" in punct["newline"] and ",," in punct["two_commas"]


def test_the_live_plan_keeps_within_its_elevenlabs_cap_for_all_but_the_last_calls():
    study = load_plan(PLAN).study
    used = 0
    for call in ordered_calls(study, "elevenlabs"):
        used += len(call.request.text)
        if used > 6000:
            assert call.take or call.section in ("seed", "join")
            break


def test_boundary_index_matches_letters_not_punctuation_or_word_splits():
    words = [("Your", 0, 1), ("new", 1, 2), ("address", 2, 3), ("is,", 3, 4), ("Maple", 5, 6)]
    assert boundary_index("Your new address is", words) == 3
    assert boundary_index("Your newaddress is", words) == 3
    assert boundary_index("Something else entirely", words) is None
    assert boundary_index("Your new", words[:2]) is None  # nothing was heard after the boundary


def test_collect_measures_pauses_pace_and_writes_results(tmp_path):
    study = _study()
    provider = get_provider("synthetic", out_dir=tmp_path / "audio")
    records = collect(ordered_calls(study, "synthetic"), {"synthetic": provider},
                      CacheStore(tmp_path / "cache", "replay"), None, log=lambda m: None)
    assert {r["status"] for r in records} == {"ok"}
    marks = punct_pauses(records)["hi-IN"]
    assert marks["comma"][0] > marks["nothing"][0] + 0.08
    factors, noise = pace_factors(records)
    assert noise == 0
    assert factors["hi-IN"][0.75][0] == pytest.approx(0.75, rel=0.08)
    assert factors["hi-IN"][1.25][0] == pytest.approx(1.25, rel=0.08)
    assert pace_verdict(factors["hi-IN"], noise) is Verdict.works

    write_results(records, tmp_path / "out", "2026-12-24")
    rows = [CapabilityRow.model_validate(r)
            for r in json.loads((tmp_path / "out" / "capabilities.json").read_text("utf-8"))]
    assert {r.need for r in rows} == set(Need) and len(rows) == len(Need)
    with (tmp_path / "out" / "probe.csv").open(encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert {r["measure"] for r in written} >= {"duration_s", "pause_s"}


def test_rows_of_a_vendor_no_longer_used_survive_a_rebuild(tmp_path):
    old = ProbeRow(provider="gone", model="m", voice="v", item_id="i", language="hi-IN", status="ok",
                   measure="duration_s", measured=1.5, unit="s")
    with (tmp_path / "probe.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(ProbeRow.model_fields))
        writer.writeheader()
        writer.writerow(old.model_dump(mode="json"))
    gone = {"provider": "gone", "model": "m", "need": "seed", "evidence": "kept"}
    (tmp_path / "capabilities.json").write_text(json.dumps([gone]), "utf-8")
    for _ in range(2):  # the second run replaces the measured rows and keeps the old ones once
        write_results(_pace_clips({0.7: 0.7, 1.3: 1.3}), tmp_path, "2026-12-24")
        rows = json.loads((tmp_path / "capabilities.json").read_text("utf-8"))
        assert len(rows) == len(Need) + 1 and rows[-1] == gone
        with (tmp_path / "probe.csv").open(encoding="utf-8") as f:
            kept = [r for r in csv.DictReader(f) if r["provider"] == "gone"]
        assert [r["measured"] for r in kept] == ["1.5"]


@pytest.mark.parametrize("factors, verdict", [
    ({0.7: [0.71, 0.73], 1.3: [1.28, 1.35]}, Verdict.works),
    ({0.7: [0.98, 1.0], 1.3: [1.01, 0.99]}, Verdict.ignored),
    ({0.7: [0.72], 1.3: [1.02]}, Verdict.untested),  # one side only
    ({0.7: [], 1.3: [1.3]}, Verdict.untested),
])
def test_pace_verdict(factors, verdict):
    assert pace_verdict(factors, 0.02) is verdict


@pytest.mark.parametrize("factors, noise", [
    ({0.7: [0.70, 0.72], 1.3: [1.30, 1.28]}, 0.335),  # obeyed, but the noise hides it
    ({0.85: [0.86, 0.84, 0.85, 0.86], 1.15: [1.15, 1.14, 1.16, 1.15]}, 0.19),
    ({0.7: [1.0], 1.3: [1.0]}, None),  # no repeats: the noise is unknown
    ({0.7: [0.7], 0.85: [1.2], 1.3: [1.3]}, 0.05),  # a middle step goes the wrong way
])
def test_pace_is_not_judged_when_it_could_not_be_seen(factors, noise):
    assert pace_verdict(factors, noise) is Verdict.untested


def _clip(section, item, variant, take=0, **measured):
    return {"provider": "sarvam", "model": "bulbul:v3", "voice": "default",
            "section": section, "item": item,
            "variant": variant, "take": take, "language": "hi-IN", "status": "ok", **measured}


def _pace_clips(speeds, takes=(2.0, 2.0, 2.0), cut=()):
    clips = []
    for k in range(4):
        item = f"s{k}"
        clips += [_clip("pace", item, "default", t, phonated_s=s, cut_off=0.0) for t, s in enumerate(takes)]
        clips += [_clip("pace", item, str(x), phonated_s=2.0 / f, cut_off=float(item in cut))
                  for x, f in speeds.items()]
    return clips


def _row(clips, need):
    return next(r for r in capability_rows(clips, "2026-12-24") if r.need is need)


def test_a_middle_pace_step_that_does_nothing_is_named():
    row = _row(_pace_clips({0.7: 0.7, 0.85: 0.99, 1.3: 1.3}), Need.request_pace)
    assert row.verdict is Verdict.works
    assert row.evidence.startswith("Partly:") and "0.85 in hi-IN" in row.evidence


def test_pace_baseline_is_the_median_take_and_unrepeated_runs_are_unknown():
    factors, noise = pace_factors(_pace_clips({1.3: 1.3}, takes=(1.6, 2.0, 2.0)))
    assert factors["hi-IN"][1.3][0] == pytest.approx(1.3) and noise == pytest.approx(0.2)
    assert pace_factors(_pace_clips({1.3: 1.3}, takes=(2.0,)))[1] is None
    row = _row(_pace_clips({0.7: 1.0, 1.3: 1.0}, takes=(2.0,)), Need.request_pace)
    assert row.verdict is Verdict.untested


def test_clips_that_stop_in_mid_sound_are_reported(tmp_path):
    clips = _pace_clips({0.7: 0.7, 1.3: 1.3}, cut=("s0",))
    assert "2 of 20 pace clips stop in mid-sound" in _row(clips, Need.request_pace).evidence
    write_results(clips, tmp_path, "2026-12-24")
    with (tmp_path / "probe.csv").open(encoding="utf-8") as f:
        flags = [r["measured"] for r in csv.DictReader(f) if r["measure"] == "cut_off"]
    assert len(flags) == 20 and flags.count("1.0") == 2


def test_marks_that_do_nothing_are_rarely_called_a_pause():
    # One clip per mark and language, all drawn from the pauses measured with no mark at all.
    measured = [0.0, 0.0, 0.01, 0.125, 0.142, 0.162, 0.167, 0.27, 0.285]
    rng, called = np.random.default_rng(1), 0
    marks = ["nothing", "comma", "stop", "ellipsis", "dash", "newline", "two_commas"]
    for _ in range(400):
        clips = [_clip("punct", f"p{k}", m, pause_s=float(rng.choice(measured)))
                 for k in range(4) for m in marks]
        called += _row(clips, Need.punctuation_pause).verdict is Verdict.works
    assert called / 400 < 0.1


def test_f0_join_jump_in_semitones():
    sr = 16000
    t = np.arange(sr) / sr
    low, high = (0.3 * np.sign(np.sin(2 * np.pi * f * t)) for f in (150.0, 300.0))
    assert f0_join_jump(low, high, sr) == pytest.approx(12, abs=0.2)
    assert math.isnan(f0_join_jump(low, np.zeros(sr), sr))


def test_the_study_guard_stops_at_its_own_cap(tmp_path):
    shared = CostGuard(tmp_path / "shared.jsonl", max_spend_inr=1000)
    guard = StudyGuard(tmp_path / "own.jsonl", shared, {"sarvam": 1.0}, {"elevenlabs": 10})
    key = guard.reserve("sarvam", "bulbul:v3", 100, 0.6)
    guard.settle(key, "sarvam", "bulbul:v3", 100, 0.6, "ok")
    with pytest.raises(OverBudget):
        guard.reserve("sarvam", "bulbul:v3", 100, 0.6)
    with pytest.raises(OverBudget):
        guard.reserve("elevenlabs", "eleven_v3", 11, 0.0)
    assert guard.spent() == {"sarvam": (100, 0.6)}
    assert shared.totals()[0] == pytest.approx(0.6)
