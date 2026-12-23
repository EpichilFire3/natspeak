"""The realiser, on the synthetic voice. Plans and capability rows are built by hand; no vendor is called."""

import base64
import html
import io
import json
import re

import httpx
import numpy as np
import pytest
import soundfile as sf

from voice_ai.adapt import friction
from voice_ai.adapt.models import (
    Attempt,
    CapabilityRow,
    Level,
    Lever,
    LeverUse,
    Need,
    Plan,
    ShapedSpan,
    SpanTarget,
    span_rate,
)
from voice_ai.adapt.realise import realise
from voice_ai.analysis.measures import find_pauses
from voice_ai.analysis.spans import active_level_dbfs, measure_span
from voice_ai.audio import read_wav, sha256_file, write_wav
from voice_ai.cache.store import CacheStore
from voice_ai.contracts import (
    CriticalSpan,
    SynthRequest,
    SynthResult,
    SynthStatus,
    Utterance,
    Verdict,
)
from voice_ai.cost.guard import CostGuard
from voice_ai.providers.google_chirp import GoogleChirpProvider
from voice_ai.providers.synthetic import SyntheticProvider
from voice_ai.quality.clicks import detect_clicks
from voice_ai.text.spoken import say

PHONE = "9876543210"
GROUPS = say("phone", PHONE, "hi-IN", groups=[3, 3, 4])
HEAD, TAIL = "आपका नया नंबर", "है। कृपया इसे लिख लीजिए।"
TEXT = f"{HEAD} {GROUPS} {TAIL}"


class Caps:
    """Nothing is usable unless named in `works`: need -> parameter name."""

    def __init__(self, **works):
        self.works = works

    def lookup(self, provider, model, voice, need):
        native = self.works.get(need.value)
        offers = {Need.request_pace: "pace"}.get(need)
        return CapabilityRow(
            provider=provider, model=model, voice=voice, need=need, native=native or offers,
            verdict=Verdict.works if native else Verdict.untested, languages=["hi-IN"] if native else [],
        )  # fmt: skip


PACE = Caps(request_pace="pace")


def utterance(text=None) -> Utterance:
    text = text or f"{HEAD} {PHONE} {TAIL}"
    a = text.index(PHONE)
    return Utterance(
        id="u/1", language="hi-IN", text=text,
        spans=[CriticalSpan(kind="phone", char_start=a, char_end=a + len(PHONE), value=PHONE)],
    )  # fmt: skip


def shaped(text=TEXT, *, occurrence=0, at=0, before=300, group=400, after=300, max_rate=2.5) -> ShapedSpan:
    start = text.index(GROUPS, at)
    groups, pos = [], start
    for part in GROUPS.split(", "):
        groups.append((pos, pos + len(part)))
        pos += len(part) + 2
    target = SpanTarget(
        kind="phone", language="hi-IN", rate_unit="digits_s", max_rate=max_rate, pause_before_ms=before,
        pause_after_ms=after, group_pause_ms=group, grouping=[3, 3, 4],
    )  # fmt: skip
    return ShapedSpan(span_index=0, occurrence=occurrence, char_start=start, char_end=start + len(GROUPS),
                      groups=groups, units=10, target=target)  # fmt: skip


def plan(level, *levers, text=TEXT, spans=None, **kw) -> Plan:
    return Plan(level=level, text=text, spans=spans or [shaped(text)], levers=list(levers), **kw)


def stitch(value):
    return LeverUse(lever=Lever.stitch_span, span_index=0, param="pace", value=value)


def warp(lever, value=None):
    return LeverUse(lever=lever, span_index=0, value=value)


@pytest.fixture
def run(tmp_path):
    def go(p, caps=PACE, *, provider="synthetic", utt=None, index=0, out="out", **kw):
        kw.setdefault("store", CacheStore(tmp_path / "cache", "replay"))
        return realise(p, utt or utterance(), provider=provider, model="synthetic-v1", caps=caps,
                       attempt_index=index, out_dir=tmp_path / out, **kw)  # fmt: skip

    return go


def measure(attempt, timing):
    audio, sr = read_wav(attempt.audio_path)
    s = attempt.plan.spans[0]
    m = measure_span(audio, sr, timing, s.char_start, s.char_end)
    return m, span_rate(s.units, m.start_s, m.end_s, m.inner_pauses_s)


def silence_at(attempt, timing, char):
    """Length of the silence between the words on either side of `char`, as find_pauses measures it."""
    audio, sr = read_wav(attempt.audio_path)
    lo = [w for w in timing.words if w.char_end <= char][-1].end - 0.05
    hi = [w for w in timing.words if w.char_start >= char][0].start + 0.05
    return max((b - a for a, b in find_pauses(audio, sr, min_s=0.02) if a < hi and b > lo), default=0.0)


def check_offsets(attempt, timing):
    assert timing.audio_sha256 == sha256_file(attempt.audio_path)
    assert all(attempt.plan.text[w.char_start : w.char_end] == w.text for w in timing.words)
    assert timing.words[-1].end <= attempt.duration_s + 1e-6


def test_level0_is_one_request_with_the_vendors_timing(run):
    p = Plan(level=Level.default, text=f"{HEAD} {PHONE} {TAIL}")
    attempt, timing, events = run(p, Caps())
    assert attempt.status is SynthStatus.ok and attempt.audio_path.exists()
    assert len(attempt.request_hashes) == 1 and not attempt.joins_s and not events
    assert timing.source == "synthetic"
    check_offsets(attempt, timing)


def test_stitched_span_is_slowed_by_what_was_asked(run):
    _, base_rate = measure(*run(plan(Level.native, stitch(1.0)))[:2])
    for pace in (0.8, 0.7):
        attempt, timing, _ = run(plan(Level.native, stitch(pace)), index=1)
        _, rate = measure(attempt, timing)
        assert rate / base_rate == pytest.approx(pace, rel=0.10)
        assert len(attempt.request_hashes) == 3
        check_offsets(attempt, timing)


def test_stitched_joins_have_the_target_pause_no_click_and_matched_level(run):
    attempt, timing, _ = run(plan(Level.native, stitch(0.75)))
    span = attempt.plan.spans[0]
    for at in (span.char_start, span.char_end):
        assert silence_at(attempt, timing, at) == pytest.approx(0.300, abs=0.030)
    audio, sr = read_wav(attempt.audio_path)
    assert len(attempt.joins_s) == 4
    assert detect_clicks(audio, sr, attempt.joins_s).passed
    a, b, c, d = (int(t * sr) for t in attempt.joins_s)
    around = np.concatenate([audio[:a], audio[d:]])
    assert abs(active_level_dbfs(audio[b:c], sr) - active_level_dbfs(around, sr)) <= 1.0


def test_stitch_never_cuts_inside_a_word(run):
    text = f"{HEAD} {GROUPS}वाला है।"
    attempt, timing, _ = run(plan(Level.native, stitch(0.8), text=text), utt=utterance())
    assert attempt.status is SynthStatus.ok and len(attempt.request_hashes) == 3
    assert [w.text for w in timing.words][-2:] == ["शून्यवाला", "है"]
    check_offsets(attempt, timing)


def test_warp_sets_pauses_and_slows_to_the_target(run):
    base = run(plan(Level.text, LeverUse(lever=Lever.punctuation, span_index=0)))
    levers = [warp(Lever.warp_pause), warp(Lever.warp_rate, 0.8), warp(Lever.warp_emphasis)]
    attempt, timing, events = run(plan(Level.warp, *levers), index=1, previous=(base[0], base[1]))
    assert attempt.status is SynthStatus.ok and attempt.request_hashes == base[0].request_hashes
    assert attempt.cost_inr == 0 and attempt.cpu_s > 0
    span = attempt.plan.spans[0]
    wanted = {span.char_start: 0.3, span.char_end: 0.3, span.groups[0][1]: 0.4, span.groups[1][1]: 0.4}
    for at, seconds in wanted.items():
        assert silence_at(attempt, timing, at) == pytest.approx(seconds, abs=0.030)
    assert measure(attempt, timing)[1] < measure(*base[:2])[1] * 0.9
    audio, sr = read_wav(attempt.audio_path)
    assert detect_clicks(audio, sr, attempt.joins_s).passed
    check_offsets(attempt, timing)
    assert sorted(e.need for e in events) == ["exact_pause", "span_emphasis", "span_pace"]
    assert sum(e.cpu_s for e in events) == pytest.approx(attempt.cpu_s, rel=0.05)


def test_warp_without_a_rate_value_aims_at_the_target_and_keeps_the_floor(run):
    base = run(plan(Level.text, LeverUse(lever=Lever.punctuation)))
    before = measure(*base[:2])[1]
    slow_target = [shaped(max_rate=before * 0.85)]
    attempt, timing, _ = run(plan(Level.warp, warp(Lever.warp_rate), spans=slow_target), index=1)
    assert measure(attempt, timing)[1] == pytest.approx(before * 0.85, rel=0.08)
    impossible = [shaped(max_rate=0.5)]
    attempt, timing, _ = run(plan(Level.warp, warp(Lever.warp_rate), spans=impossible), index=2)
    assert measure(attempt, timing)[1] > before * 0.65


def test_each_unusable_need_is_one_event_and_is_appended(run, tmp_path):
    levers = [warp(Lever.warp_pause), warp(Lever.warp_pause), warp(Lever.warp_rate, 0.8)]
    _, _, first = run(plan(Level.warp, *levers))
    _, _, second = run(plan(Level.native, stitch(0.8)), index=1)
    assert sorted(e.need for e in first) == ["exact_pause", "span_pace"]
    assert sorted(e.need for e in second) == ["continuity", "exact_pause", "span_pace"]
    reasons = {e.need: e.reason for e in first + second}
    assert reasons[Need.exact_pause] == "missing" and reasons[Need.continuity] == "missing"
    assert all(e.utterance_id == "u/1" and e.span_kind == "phone" for e in first + second)
    assert friction.load(tmp_path / "out" / "friction.jsonl") == first + second


def test_a_usable_control_records_nothing_and_another_language_is_untested(run):
    p = plan(Level.native, LeverUse(lever=Lever.pace_request, param="pace", value=0.8), params={"pace": 0.8})
    assert run(p)[2] == []
    hindi_only = Caps(request_pace="pace")
    other = utterance().model_copy(update={"language": "mr-IN"})
    [event] = run(p, hindi_only, utt=other, index=1)[2]
    assert event.need is Need.request_pace and event.reason == "untested"


def test_punctuation_that_draws_no_pause_is_an_event(run):
    text = TEXT.replace(",", "")
    s = shaped()
    start = text.index(GROUPS.split(", ")[0])
    groups, pos = [], start
    for part in GROUPS.split(", "):
        groups.append((pos, pos + len(part)))
        pos += len(part) + 1
    span = s.model_copy(update={"char_start": start, "char_end": pos - 1, "groups": groups})
    p = plan(Level.text, LeverUse(lever=Lever.punctuation), text=text, spans=[span])
    [event] = run(p, Caps())[2]
    assert event.need is Need.punctuation_pause and event.reason == "ignored"


def test_a_refused_request_is_a_failed_attempt(run):
    p = plan(Level.native, LeverUse(lever=Lever.pace_request, value=99.0), params={"pace": 99.0})
    attempt, timing, events = run(p)
    assert attempt.status is SynthStatus.rejected and attempt.audio_path is None and timing is None
    assert "pace" in attempt.error
    assert [(e.need, e.reason) for e in events] == [(Need.request_pace, "rejected")]


def test_a_refused_piece_fails_the_stitched_attempt(run):
    attempt, _, events = run(plan(Level.native, stitch(99.0)))
    assert attempt.status is SynthStatus.rejected and attempt.audio_path is None
    assert len(attempt.request_hashes) == 2
    assert {e.need: e.reason for e in events}[Need.request_pace] == "rejected"


class Paid(SyntheticProvider):
    """The synthetic voice posing as a paid vendor that returns no timings."""

    name = "paid"

    def __init__(self, out_dir):
        super().__init__(out_dir)
        self.calls = 0

    def estimate_cost(self, req):
        return len(req.text) * 0.01

    def synth(self, req):
        self.calls += 1
        result = super().synth(req)
        return result.model_copy(update={"provider_timing": None, "cost_estimate": self.estimate_cost(req)})


def guard(tmp_path, cap):
    prices = {"usd_inr": {"rate": 85}, "providers": {"paid": {
        "currency": "INR", "default": {"price": 100, "per_chars": 10_000}, "models": {}}}}  # fmt: skip
    return CostGuard(tmp_path / "cache" / "ledger.jsonl", cap, prices=prices)


def exact_times(provider):
    """An aligner that answers with the synthetic voice's own timing for the text."""
    calls = []

    def align(path, text, language):
        calls.append(text)
        req = SynthRequest(provider="paid", model="synthetic-v1", text=text, language=language)
        return provider.render(req).timing.model_copy(update={"source": "test-aligner"})

    align.calls = calls
    return align


def test_over_the_cap_is_a_failed_attempt_and_nothing_is_sent(run, tmp_path):
    vendor = Paid(tmp_path / "vendor")
    attempt, timing, _ = run(
        plan(Level.text), provider=vendor, guard=guard(tmp_path, 0.01),
        store=CacheStore(tmp_path / "cache", "record"),
    )  # fmt: skip
    assert attempt.status is SynthStatus.error and "over budget" in attempt.error
    assert vendor.calls == 0 and timing is None and attempt.cost_inr == 0


def test_a_cache_miss_in_replay_is_a_failed_attempt(run, tmp_path):
    vendor = Paid(tmp_path / "vendor")
    attempt, _, _ = run(plan(Level.text), provider=vendor)
    assert attempt.status is SynthStatus.error and "no cached response" in attempt.error
    assert vendor.calls == 0


def test_no_vendor_timing_uses_the_aligner_and_a_rerun_costs_no_call(run, tmp_path):
    vendor = Paid(tmp_path / "vendor")
    aligner = exact_times(vendor)
    kw = dict(provider=vendor, aligner=aligner, guard=guard(tmp_path, 100),
              store=CacheStore(tmp_path / "cache", "record"))  # fmt: skip
    attempt, timing, events = run(plan(Level.text), **kw)
    assert timing.source == "test-aligner" and aligner.calls == [TEXT]
    assert [e.need for e in events] == [Need.word_timings]
    assert attempt.cost_inr == pytest.approx(len(TEXT) * 0.01)
    again, _, _ = run(plan(Level.text), **kw)
    assert vendor.calls == 1 and again.cost_inr == attempt.cost_inr
    assert again.audio_path == attempt.audio_path

    stitched, timing, events = run(plan(Level.native, stitch(0.8)), Caps(request_pace="pace"), **kw)
    assert stitched.status is SynthStatus.ok and aligner.calls[-1] == TEXT
    by_need = {e.need: e for e in events}
    assert set(by_need) == {Need.span_pace, Need.exact_pause, Need.continuity, Need.word_timings}
    assert sum(e.cost_inr for e in events) < 0.1
    assert by_need[Need.word_timings].latency_ms > 0

    run(plan(Level.text), draw=2, **kw)
    assert vendor.calls == 5  # 1, then 3 pieces, then draw 2 has its own store
    assert (tmp_path / "cache" / "draw2" / "paid").is_dir()
    assert not (tmp_path / "cache" / "draw2" / "ledger.jsonl").exists()


def test_say_twice_says_where_the_repeat_starts(run):
    text = f"{TEXT} दोबारा सुनिए, {GROUPS}।"
    spans = [shaped(text), shaped(text, occurrence=1, at=len(TEXT))]
    for levers in ([LeverUse(lever=Lever.say_twice, span_index=0)], [stitch(0.8), warp(Lever.warp_pause)]):
        level = Level.warp if len(levers) > 1 else Level.text
        attempt, timing, _ = run(plan(level, *levers, text=text, spans=spans, say_twice=True))
        assert isinstance(attempt, Attempt) and attempt.status is SynthStatus.ok
        lead = next(w for w in timing.words if w.char_start >= text.index("दोबारा"))
        before = [w for w in timing.words if w.char_start < lead.char_start][-1]
        assert before.end <= attempt.repeat_start_s <= lead.start


def test_a_slowed_reading_is_not_warped_again(run):
    slowed = run(plan(Level.native, stitch(0.8)))
    attempt, timing, _ = run(plan(Level.warp, warp(Lever.warp_rate, 0.8)), index=1, previous=slowed[:2])
    assert len(attempt.request_hashes) == 1 and attempt.request_hashes[0] not in slowed[0].request_hashes


def test_the_policys_own_plans_are_realised(run):
    from voice_ai.adapt.capabilities import load_capabilities
    from voice_ai.adapt.models import ListenerContext
    from voice_ai.adapt.policy import make_plan

    caps, utt = load_capabilities(probe_dir="/nonexistent"), utterance()
    previous = None
    for level in Level:
        for twice in (None, 0) if level else (None,):
            p = make_plan(utt, ListenerContext(), level, caps, "synthetic", "synthetic-v1", say_twice=twice)
            attempt, timing, events = run(p, caps, index=int(level), previous=previous)
            assert attempt.status is SynthStatus.ok, attempt.error
            check_offsets(attempt, timing)
            audio, sr = read_wav(attempt.audio_path)
            assert detect_clicks(audio, sr, attempt.joins_s).passed
            assert len({e.need for e in events}) == len(events)
            assert (attempt.repeat_start_s is None) == (twice is None)
            previous = (attempt, timing) if level is Level.text else previous


def chirp(tmp_path):
    """The real Chirp adapter on a fake transport that answers with the synthetic voice; bodies are kept."""
    voice, sent = SyntheticProvider(tmp_path / "fake"), []

    def speak(text):
        req = SynthRequest(provider="google_chirp", model="synthetic-v1", text=text, language="hi-IN")
        return voice.render(req)

    def handle(request):
        body = json.loads(request.content)["input"]
        sent.append(body)
        spoken = body.get("text") or html.unescape(re.sub(r"<[^>]+>", "", body["ssml"]))
        r, buffer = speak(spoken), io.BytesIO()
        sf.write(buffer, r.audio, r.sr, format="WAV", subtype="PCM_16")
        return httpx.Response(200, json={"audioContent": base64.b64encode(buffer.getvalue()).decode()})

    client = httpx.Client(transport=httpx.MockTransport(handle))
    provider = GoogleChirpProvider(tmp_path / "vendor", client=client, token="t")
    prices = {"usd_inr": {"rate": 85}, "providers": {"google_chirp": {
        "currency": "INR", "default": {"price": 1, "per_chars": 10_000}, "models": {}}}}  # fmt: skip
    kw = dict(
        provider=provider, store=CacheStore(tmp_path / "cache", "record"),
        guard=CostGuard(tmp_path / "cache" / "ledger.jsonl", 100, prices=prices),
        aligner=lambda path, text, language: speak(text).timing.model_copy(update={"source": "test"}),
    )  # fmt: skip
    return kw, sent


@pytest.mark.parametrize("text", [f"{HEAD} {PHONE} {TAIL}", f"{PHONE} {HEAD} {TAIL}"])
def test_stitched_pieces_get_only_their_own_breaks(run, tmp_path, text):
    from voice_ai.adapt.models import ListenerContext
    from voice_ai.adapt.policy import make_plan

    kw, sent = chirp(tmp_path)
    caps, utt = Caps(request_pace="pace", exact_pause="breaks"), utterance(text)
    p = make_plan(utt, ListenerContext(), Level.native, caps, "google_chirp", "chirp3-hd")
    assert p.params["breaks"] and any(u.lever is Lever.stitch_span for u in p.levers)
    attempt, timing, _ = run(p, caps, utt=utt, **kw)
    assert attempt.status is SynthStatus.ok, attempt.error
    breaks = 0
    for body in sent:
        ssml = body.get("ssml", "")
        for left, right in re.findall(r"(.)<break[^>]*/>(.)", ssml):
            assert left.isspace() or right.isspace(), f"a break inside a word: {ssml}"
            breaks += 1
    assert breaks == 2  # the two pauses between digit groups; the outer two are the joins
    check_offsets(attempt, timing)


def test_stitching_keeps_the_span_pace_of_another_span_on_chirp(run, tmp_path):
    kw, sent = chirp(tmp_path)
    text = f"{TEXT} दूसरा नंबर {GROUPS} है।"
    second = shaped(text, at=len(TEXT)).model_copy(update={"span_index": 1})
    levers = [
        LeverUse(lever=Lever.stitch_span, span_index=0),
        LeverUse(lever=Lever.pace_request, span_index=1, param="ssml", value=0.8),
    ]
    p = plan(Level.native, *levers, text=text, spans=[shaped(text), second])
    spoken = f"{HEAD} {PHONE} {TAIL}"
    once = utterance(spoken)
    again = f"{spoken} दूसरा नंबर {PHONE} है।"
    a = again.rindex(PHONE)
    other = CriticalSpan(kind="phone", char_start=a, char_end=a + len(PHONE), value=PHONE)
    utt = Utterance(id="u/2", language="hi-IN", text=again, spans=[*once.spans, other])
    attempt, _, _ = run(p, Caps(span_pace="ssml"), utt=utt, **kw)
    assert attempt.status is SynthStatus.ok, attempt.error
    assert [b for b in sent if f'<prosody rate="80%">{GROUPS}</prosody>' in b.get("ssml", "")]


class Refusing(Paid):
    """Refuses the `nth` request with `code`."""

    def __init__(self, out_dir, code, nth=1):
        super().__init__(out_dir)
        self.code, self.nth = code, nth

    def synth(self, req):
        if self.calls + 1 == self.nth:
            self.calls += 1
            return SynthResult(
                request_hash="x", status=SynthStatus.rejected, error_code=self.code, error_detail="refused"
            )
        return super().synth(req)


def refused(run, tmp_path, p, code, nth=1):
    vendor = Refusing(tmp_path / "vendor", code, nth)
    store = CacheStore(tmp_path / f"cache-{code}-{nth}", "record")
    return run(p, Caps(request_pace="pace"), provider=vendor, guard=guard(tmp_path, 100),
               aligner=exact_times(vendor), store=store)  # fmt: skip


WHOLE_PACE = plan(Level.native, LeverUse(lever=Lever.pace_request, param="pace", value=0.8),
                  params={"pace": 0.8})  # fmt: skip


@pytest.mark.parametrize("code", [401, 402, 403, 404, 429])
def test_a_refusal_that_is_not_about_the_request_blames_no_control(run, tmp_path, code):
    attempt, _, events = refused(run, tmp_path, WHOLE_PACE, code)
    assert attempt.status is SynthStatus.rejected and events == []


def test_only_a_refused_request_that_carried_the_control_blames_it(run, tmp_path):
    assert [(e.need, e.reason) for e in refused(run, tmp_path, WHOLE_PACE, 422)[2]] == [
        (Need.request_pace, "rejected")
    ]
    for nth in (1, 3):  # the plain pieces carry no pace
        events = refused(run, tmp_path, plan(Level.native, stitch(0.8)), 400, nth)[2]
        assert "rejected" not in {e.reason for e in events}
    events = refused(run, tmp_path, plan(Level.native, stitch(0.8)), 400, 2)[2]
    assert {e.need: e.reason for e in events}[Need.request_pace] == "rejected"


@pytest.mark.parametrize("nth", [2, 3])
def test_money_spent_on_a_failed_stitch_is_charged(run, tmp_path, nth):
    attempt, _, events = refused(run, tmp_path, plan(Level.native, stitch(0.8)), 429, nth)
    assert attempt.cost_inr > 0
    assert sum(e.cost_inr for e in events) == pytest.approx(attempt.cost_inr)


def test_a_slowed_stitch_also_records_the_missing_exact_pause(run):
    attempt, _, events = run(plan(Level.native, stitch(0.8)))
    by_need = {e.need: e for e in events}
    assert set(by_need) == {Need.span_pace, Need.exact_pause, Need.continuity}
    assert "digit groups" in by_need[Need.exact_pause].workaround
    usable = Caps(request_pace="pace", exact_pause="breaks")
    assert Need.exact_pause not in {e.need for e in run(plan(Level.native, stitch(0.8)), usable)[2]}


def test_every_join_of_a_stitch_is_level_matched(run, tmp_path):
    class Uneven(Paid):
        def synth(self, req):
            result = super().synth(req)
            if req.text.startswith(HEAD):
                audio, sr = read_wav(result.audio_path)
                write_wav(result.audio_path, audio * 0.5, sr)
            return result

    vendor = Uneven(tmp_path / "vendor")
    attempt, _, _ = run(
        plan(Level.native, stitch(0.8)), provider=vendor, guard=guard(tmp_path, 100),
        aligner=exact_times(vendor), store=CacheStore(tmp_path / "cache", "record"),
    )  # fmt: skip
    audio, sr = read_wav(attempt.audio_path)
    edges = [0, *(int(t * sr) for t in attempt.joins_s), len(audio)]
    levels = [active_level_dbfs(audio[a:b], sr) for a, b in zip(edges[::2], edges[1::2], strict=True)]
    assert len(levels) == 3 and np.abs(np.diff(levels)).max() <= 1.0


def test_a_rerun_does_not_repeat_its_friction_lines(run, tmp_path):
    for _ in range(3):
        events = run(plan(Level.native, stitch(0.8)))[2]
    assert len(friction.load(tmp_path / "out" / "friction.jsonl")) == len(events)


@pytest.mark.parametrize("error", [ImportError, MemoryError, IndexError, KeyError])
def test_a_crashing_aligner_keeps_the_paid_attempt(run, tmp_path, error):
    def aligner(path, text, language):
        raise error("boom")

    vendor = Paid(tmp_path / "vendor")
    kw = dict(provider=vendor, aligner=aligner, guard=guard(tmp_path, 100),
              store=CacheStore(tmp_path / "cache", "record"))  # fmt: skip
    with pytest.warns(UserWarning, match="aligner failed"):
        attempt, timing, _ = run(plan(Level.text), **kw)
    assert attempt.status is SynthStatus.ok and attempt.cost_inr > 0 and timing is None
    with pytest.warns(UserWarning, match="aligner failed"):
        attempt, _, _ = run(plan(Level.warp, warp(Lever.warp_pause)), index=1, **kw)
    assert attempt.status is SynthStatus.error and "word times" in attempt.error
