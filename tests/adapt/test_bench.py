"""The benchmark runner and report. Policy, realiser and loop are stubbed, except in the last test."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from voice_ai.adapt import bench_run, policy
from voice_ai.adapt.bench_run import (
    UNSCORED,
    NotRun,
    clip_audio,
    export_for_judge,
    load_clips,
    load_rows,
    run_bench,
    score_from_transcripts,
    score_live,
    score_panel,
)
from voice_ai.adapt.models import (
    Attempt,
    Budget,
    Channel,
    Condition,
    FrictionEvent,
    FrictionReason,
    Level,
    Need,
    Plan,
    ShapedSpan,
    SpanTarget,
    StopReason,
    Trace,
    VendorRef,
)
from voice_ai.adapt.report import (
    bootstrap_difference,
    mcnemar_exact,
    wilson,
    write_friction,
    write_report,
)
from voice_ai.adapt.sim import MockRecogniser
from voice_ai.audio import write_wav
from voice_ai.bench.data import load
from voice_ai.cli import app
from voice_ai.contracts import CriticalSpan, SynthStatus, Utterance
from voice_ai.stt.base import Transcript

SR = 16000
RIGHT = "Pay 500 rupees with code A B 1 2."
WRONG = "Pay some money with a code."
ALL_CHANNELS = [Channel.wideband, Channel.phone, Channel.phone_noisy]


def utterance(uid: str) -> Utterance:
    text = "Pay ₹500 with code AB12."
    spans = [
        CriticalSpan(kind="amount", char_start=4, char_end=8, value="500"),
        CriticalSpan(kind="code", char_start=19, char_end=23, value="AB12"),
    ]
    return Utterance(id=uid, language="en-IN", text=text, spans=spans)


class Scripted:
    """A recogniser that answers from the file name: the cut first reading hears nothing useful."""

    def __init__(self, name="judge", model="judge-model", simulated=False, first=WRONG, full=RIGHT):
        self.name, self.model, self.simulated = name, model, simulated
        self.first, self.full, self.calls = first, full, []

    def transcribe(self, audio_path, language):
        self.calls.append(Path(audio_path))
        text = self.first if Path(audio_path).stem.endswith("_first") else self.full
        return Transcript(text=text, language=language, provider=self.name, model=self.model)


LOOP = Scripted("loop", "loop-model")


class Engine:
    """Stands in for the policy, realiser and loop: two seconds of tone per attempt."""

    def __init__(self):
        self.made: list[tuple] = []
        self.reject: set[Level] = set()
        self.error = "rejected by the vendor"
        self.say_twice = False

    def load_capabilities(self, probe_dir=None):
        return SimpleNamespace(lookup=lambda *a: None)

    def make_plan(self, u, context, level, caps, provider, model, voice="default", baseline_s=None, **_):
        spans = [
            ShapedSpan(
                span_index=i, char_start=s.char_start, char_end=s.char_end, units=3 if i == 0 else 4,
                target=SpanTarget(kind=s.kind, language=u.language, rate_unit="syllables_s", max_rate=4),
            )
            for i, s in enumerate(u.spans)
        ]
        return Plan(level=level, text=u.text, spans=spans)

    def _attempt(self, plan, out_dir, index):
        if plan.level in self.reject:
            return Attempt(index=index, plan=plan, status=SynthStatus.rejected, error=self.error)
        path = Path(out_dir) / f"a{index}-{plan.level}.wav"
        t = np.arange(2 * SR) / SR
        write_wav(path, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), SR)
        return Attempt(
            index=index, plan=plan, audio_path=path, duration_s=2.0, cost_inr=0.5, latency_ms=10,
            repeat_start_s=1.0 if plan.say_twice else None,
        )

    def realise(self, plan, u, *, provider, model, voice, caps, attempt_index, out_dir, previous=None, **kw):
        self.made.append((u.id, "open", int(plan.level)))
        attempt = self._attempt(plan, out_dir, attempt_index)
        events = []
        if plan.level is Level.native:
            events.append(FrictionEvent(
                provider=provider, model=model, need=Need.span_pace, reason=FrictionReason.missing,
                offered="request pace only", workaround="stitched", cost_inr=0.25, utterance_id=u.id,
                attempt_index=attempt_index, language=u.language, span_kind="code",
            ))
        return attempt, None, events

    def adapt(self, u, context, *, provider, model, voice, only_plan=None, out_dir, **kw):
        self.made.append((u.id, "redraw" if only_plan else "adaptive", None))
        plan = only_plan or self.make_plan(u, context, Level.text, None, provider, model)
        if self.say_twice and only_plan is None:
            second = plan.spans[1].model_copy(
                update={"occurrence": 1, "char_start": len(u.text) + 1, "char_end": len(u.text) + 5}
            )
            plan = Plan(level=Level.text, text=f"{u.text} AB12", spans=[*plan.spans, second], say_twice=True)
        attempt = self._attempt(plan, out_dir, 0)
        ok = attempt.audio_path is not None
        trace = Trace(
            utterance_id=u.id, provider=provider, model=model, context=context, attempts=[attempt],
            chosen=0 if ok else None, stop_reason=StopReason.passed if ok else StopReason.failed,
        )
        return SimpleNamespace(trace=trace)


@pytest.fixture
def engine(monkeypatch):
    fake = Engine()
    monkeypatch.setattr(bench_run, "_engine", lambda: fake)
    monkeypatch.setattr(policy, "can_warp", lambda provider: True)  # the stand-in vendor has word times
    return fake


VENDOR = VendorRef(provider="acme", model="v1")


def run(out, scorer=None, conditions=tuple(Condition), channels=ALL_CHANNELS, items=2, **kw):
    return run_bench(
        [utterance(f"u{i}") for i in range(items)], [VENDOR], list(channels), list(conditions), LOOP,
        scorer, out, **kw,
    )


def files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


# ---------------------------------------------------------------- running


def test_one_row_per_span_condition_channel_errors_included_and_rerun_adds_nothing(tmp_path, engine):
    engine.reject = {Level.warp}
    run(tmp_path, Scripted())
    rows = load_rows(tmp_path)
    keys = {(r.utterance_id, r.condition, r.channel, r.span_index) for r in rows}
    assert len(rows) == len(keys) == 2 * 6 * 3 * 2
    failed = [r for r in rows if r.condition is Condition.level3]
    assert len(failed) == 12 and all(r.correct is None and "rejected" in r.error for r in failed)
    assert all(r.correct is True and not r.simulated for r in rows if r.condition is not Condition.level3)

    before, calls = files(tmp_path), len(engine.made)
    run(tmp_path, Scripted())
    assert len(engine.made) == calls and files(tmp_path) == before


def test_a_new_channel_only_resimulates_and_a_killed_line_is_redone(tmp_path, engine):
    run(tmp_path, conditions=[Condition.level1], channels=[Channel.phone_noisy])
    made = len(engine.made)
    with (tmp_path / "rows.jsonl").open("a") as fh:
        fh.write('{"run_id": "half')
    run(tmp_path, conditions=[Condition.level1], channels=[Channel.phone_noisy, Channel.phone])
    assert len(engine.made) == made
    assert len(load_rows(tmp_path)) == 2 * 2 * 2
    with pytest.raises(ValueError, match="split"):
        run(tmp_path, split="dev", channels=[Channel.phone_noisy])


def test_level3_bills_its_base_once(tmp_path, engine):
    run(tmp_path, conditions=[Condition.level3], channels=[Channel.phone])
    assert {r.cost_inr for r in load_rows(tmp_path)} == {0.5}
    assert (("u0", "open", 1) in engine.made) and (("u0", "open", 3) in engine.made)


def test_a_cache_miss_stops_the_run_and_is_not_recorded(tmp_path, engine):
    engine.reject, engine.error = {Level.text}, "not sent: no cached response"
    with pytest.raises(NotRun):
        run(tmp_path, conditions=[Condition.level1])
    assert not load_rows(tmp_path)
    engine.reject = set()
    run(tmp_path, conditions=[Condition.level1])
    assert all(r.error == UNSCORED for r in load_rows(tmp_path))


def test_retry_errors_redoes_only_failed_conditions(tmp_path, engine):
    engine.reject = {Level.text}
    run(tmp_path, conditions=[Condition.level0, Condition.level1])
    engine.reject, engine.made = set(), []
    run(tmp_path, conditions=[Condition.level0, Condition.level1], retry_errors=True)
    assert {m[2] for m in engine.made} == {1}
    rows = load_rows(tmp_path)
    assert len(rows) == 2 * 2 * 3 * 2 and all(r.error == UNSCORED for r in rows)


# ---------------------------------------------------------------- scoring


@pytest.mark.parametrize(
    "scorer", [Scripted("loop", "other"), Scripted("other", "loop-model"), Scripted("o", "org/LOOP-model")]
)
def test_the_loops_recogniser_is_refused_as_scorer(tmp_path, engine, scorer):
    with pytest.raises(ValueError, match="loop"):
        run(tmp_path / "a", scorer)
    run(tmp_path / "b", conditions=[Condition.level1])
    with pytest.raises(ValueError, match="loop"):
        score_live(tmp_path / "b", scorer)
    transcripts = tmp_path / "t.jsonl"
    transcripts.write_text(json.dumps({"id": "x", "model": scorer.model, "text": "a"}) + "\n")
    with pytest.raises(ValueError, match="loop"):
        score_from_transcripts(tmp_path / "b", transcripts, scorer.name)


def test_say_twice_is_scored_on_the_first_reading(tmp_path, engine):
    engine.say_twice = True
    run(tmp_path, Scripted(), conditions=[Condition.adaptive], items=1)
    rows = load_rows(tmp_path)
    assert rows and all(r.say_twice and r.correct is False and r.correct_full is True for r in rows)
    assert all(r.transcript == WRONG for r in rows)
    clip = next(c for c in load_clips(tmp_path).values() if c["channel"] == "phone")
    heard, sr = clip_audio(tmp_path, clip, first=True)
    assert len(heard) / sr == pytest.approx(1.0, abs=0.01)


def test_only_the_finished_audio_stays_on_disk(tmp_path, engine):
    run(tmp_path, Scripted(), conditions=[Condition.level0, Condition.adaptive], items=1)
    audio = sorted(str(p.relative_to(tmp_path).parent) for p in tmp_path.rglob("*") if p.suffix != ""
                   and p.suffix in (".wav", ".flac"))  # fmt: skip
    assert audio == ["audio/finished"] * 2
    assert not list((tmp_path / "work").iterdir()) and not list(tmp_path.glob(".scoring-*"))
    (info, *_) = [sf.info(p) for p in (tmp_path / "audio" / "finished").iterdir()]
    assert (info.format, info.subtype) == ("FLAC", "PCM_16")
    clip = next(iter(load_clips(tmp_path).values()))
    assert np.array_equal(clip_audio(tmp_path, clip)[0], clip_audio(tmp_path, clip)[0])


def test_a_vendor_without_word_times_is_not_run_at_level3(tmp_path, engine, monkeypatch):
    monkeypatch.setattr(policy, "can_warp", lambda provider: False)
    said: list[str] = []
    run(tmp_path, conditions=[Condition.level1, Condition.level3], items=1, progress=said.append)
    assert {r.condition for r in load_rows(tmp_path)} == {Condition.level1}
    assert any("level3 left out" in line for line in said)
    assert not any(m[2] == int(Level.warp) for m in engine.made)


def test_export_then_score_from_transcripts(tmp_path, engine):
    engine.say_twice = True
    out = tmp_path / "run"
    run(out, conditions=[Condition.level1, Condition.adaptive], items=1)
    manifest = export_for_judge(out, tmp_path / "judge")
    entries = [json.loads(x) for x in manifest.read_text().splitlines()]
    # 3 level1 clips, 3 adaptive clips and their 3 first readings; level0 was made but not asked for.
    assert len(entries) == 9 == len({e["id"] for e in entries})
    assert all(set(e) == {"id", "path", "language"} for e in entries)
    info = sf.info(tmp_path / "judge" / entries[0]["path"])
    assert (info.subtype, info.channels) == ("PCM_16", 1)

    answers = tmp_path / "t.jsonl"
    answers.write_text("".join(
        json.dumps({"id": e["id"], "model": "openai/big", "text": WRONG if "|first" in e["id"] else RIGHT})
        + "\n" for e in entries if "phone_noisy" not in e["id"]
    ))
    assert score_from_transcripts(out, answers, "kaggle") == (8, 4)
    for r in load_rows(out):
        if r.channel is Channel.phone_noisy:
            assert r.correct is None and r.error == UNSCORED
        else:
            assert r.recogniser == "kaggle" and r.correct_full is True and r.error is None
            assert r.correct is (r.condition is Condition.level1)
    with pytest.raises(ValueError, match="not scored"):
        write_report(out, tmp_path / "report")
    write_report(out, tmp_path / "report", allow_unscored=True)
    assert "4 rows are not scored" in (tmp_path / "report" / "report.md").read_text()

    live = Scripted()
    assert score_live(out, live) == (4, 0)


def test_rescoring_with_a_real_judge_clears_a_simulated_scorers_flag(tmp_path, engine):
    closed = (Condition.adaptive, Condition.redraw)
    run(tmp_path / "real", conditions=[Condition.level0, Condition.adaptive])
    mock_loop = Scripted("mockloop", "mock-model", simulated=True)
    run_bench(
        [utterance("u0")], [VENDOR], ALL_CHANNELS, [Condition.level0, Condition.adaptive], mock_loop, None,
        tmp_path / "sim",
    )
    for out in (tmp_path / "real", tmp_path / "sim"):
        score_live(out, Scripted("fake", "fake-model", simulated=True))
        assert all(r.simulated for r in load_rows(out))
        entries = export_for_judge(out, out / "judge").read_text().splitlines()
        answers = out / "t.jsonl"
        answers.write_text("".join(
            json.dumps({"id": json.loads(x)["id"], "model": "big", "text": RIGHT}) + "\n" for x in entries
        ))
        score_from_transcripts(out, answers, "kaggle")
    assert not any(r.simulated for r in load_rows(tmp_path / "real"))
    # What a mock loop chose stays simulated whoever judges it; level 0 never went through the loop.
    assert all(r.simulated is (r.condition in closed) for r in load_rows(tmp_path / "sim"))


def test_a_real_vendor_with_a_mock_loop_is_warned_about(tmp_path, engine):
    said = []
    run_bench(
        [utterance("u0")], [VENDOR], ALL_CHANNELS, list(Condition),
        Scripted("mockloop", "mock-model", simulated=True), Scripted(), tmp_path, progress=said.append,
    )
    assert any("simulated loop recogniser" in line for line in said)
    report = write_report(tmp_path, tmp_path / "report").read_text()
    assert "are in different parts" in report


def test_an_unhandled_span_is_wrong_even_when_it_is_heard(tmp_path, engine):
    plan = engine.make_plan

    def unhandled_code(*args, **kw):
        made = plan(*args, **kw)
        made.spans[1].handled = False
        return made

    engine.make_plan = unhandled_code
    run(tmp_path, Scripted(), conditions=[Condition.level1])
    rows = load_rows(tmp_path)
    assert all(r.correct is r.handled and r.correct_full is r.handled for r in rows)
    assert {r.handled for r in rows} == {True, False}
    write_report(tmp_path, tmp_path / "report")
    with (tmp_path / "report" / "hand_check.csv").open() as fh:
        assert not list(csv.DictReader(fh))  # the list is for checking the matcher, which heard these


@pytest.mark.parametrize("name", ["rows.jsonl", "traces.jsonl", "clips.jsonl"])
@pytest.mark.parametrize("cut", ["inside a character", "before the newline"])
def test_a_run_resumes_after_its_last_line_was_cut(tmp_path, engine, name, cut):
    run(tmp_path, conditions=[Condition.level1], items=1)
    path = tmp_path / name
    if cut == "inside a character":
        with path.open("ab") as fh:
            fh.write('{"text": "\u0928'.encode()[:-1])
    else:
        path.write_bytes(path.read_bytes().removesuffix(b"\n"))
    run(tmp_path, conditions=[Condition.level1], items=2)
    assert len(load_rows(tmp_path)) == 2 * 3 * 2
    for each in ("rows.jsonl", "traces.jsonl", "clips.jsonl"):
        assert all(json.loads(x) for x in (tmp_path / each).read_text("utf-8").splitlines())


def test_a_redone_level0_gives_the_other_conditions_their_length_reference(tmp_path, engine):
    engine.reject = {Level.default}
    run(tmp_path, conditions=[Condition.level0, Condition.level1])
    assert all(r.baseline_duration_s is None for r in load_rows(tmp_path))
    engine.reject = set()
    run(tmp_path, conditions=[Condition.level0, Condition.level1], retry_errors=True)
    assert {r.baseline_duration_s for r in load_rows(tmp_path)} == {2.0}


# ---------------------------------------------------------------- statistics and report


def test_wilson_and_mcnemar_match_hand_worked_values():
    # 8 of 10: centre (0.8 + 0.19207) / 1.38415, half 1.96 * sqrt(0.016 + 0.009604) / 1.38415.
    assert wilson(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert mcnemar_exact(1, 9) == pytest.approx(2 * (1 + 10) / 1024)
    assert mcnemar_exact(9, 1) == mcnemar_exact(1, 9)
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert mcnemar_exact(3, 3) == 1.0 and mcnemar_exact(0, 0) == 1.0
    assert bootstrap_difference({"a": [(True, False)], "b": [(True, False)]}) == (1.0, 1.0)
    lo, hi = bootstrap_difference({"a": [(True, False)], "b": [(False, False)]})
    assert (lo, hi) == (0.0, 1.0)


def test_report_tables_and_real_rows_are_not_pooled_with_simulated(tmp_path, engine):
    out = tmp_path / "run"
    run(out, Scripted())
    run_bench(
        [utterance("u0")], [VendorRef(provider="synthetic", model="synthetic-v1")], ALL_CHANNELS,
        list(Condition), LOOP, Scripted(full=WRONG), out,
    )
    report = write_report(out, tmp_path / "report").read_text()
    real, simulated = report.index("## Real rows, test set"), report.index("## SIMULATED rows, test set")
    assert real < simulated
    assert "100.0% (4/4) [51.0, 100.0]" in report[real:simulated]
    assert "0.0% (0/2)" in report[simulated:]
    assert "of 32 cells pass" in report and "Simulated, not evidence of coverage" in report
    assert "A: adaptive against redraw" in report
    with (tmp_path / "report" / "coverage.csv").open() as fh:
        assert sum(1 for _ in csv.reader(fh)) == 1 + 2 * 32
    with (tmp_path / "report" / "hand_check.csv").open() as fh:
        misses = list(csv.DictReader(fh))
    assert misses and {m["simulated"] for m in misses} == {"True"}
    assert {m["expected"] for m in misses} == {"500", "AB12"} and len(misses) <= 30
    for name in ("rows.csv", "matched.csv", "comparisons.csv"):
        assert (tmp_path / "report" / name).stat().st_size


def test_friction_document(tmp_path, engine):
    out = tmp_path / "run"
    run(out, conditions=[Condition.level2])
    row = SimpleNamespace(native=None, verdict=None, evidence="not in the docs", languages=[], lo=None,
                          hi=None, probed_on=None)
    caps = SimpleNamespace(lookup=lambda *a: row)
    text = write_friction(out, tmp_path / "friction.md", caps=caps).read_text()
    assert "## acme v1" in text and "### span pace" in text
    assert "| stitched | 2 | 0.50 |" in text
    assert "no such control" in text and "not in the docs" in text
    assert "Other needs" in text


# ---------------------------------------------------------------- the real modules, offline


def test_cli_runs_scores_and_reports_on_the_synthetic_voice(tmp_path, monkeypatch):
    monkeypatch.setenv("KIT_CACHE_MODE", "replay")
    out = tmp_path / "run"
    cli = CliRunner()
    args = ["bench", "run", "-o", str(out), "-l", "hi-IN", "-l", "en-IN", "--n", "1"]
    spans = sum(len(load(x)[0].spans) for x in ("hi-IN", "en-IN"))

    def invoke(*argv):
        done = cli.invoke(app, list(argv))
        assert done.exit_code == 0, done.output
        return done.output

    invoke(*args)
    rows = load_rows(out)
    assert len(rows) == spans * 6 * 3
    assert all(r.error == UNSCORED and r.simulated for r in rows)
    invoke(*args)
    assert len(load_rows(out)) == len(rows)
    invoke("bench", "export", str(out))
    invoke("bench", "score", str(out), "--recogniser", "mock")
    assert all(r.recogniser == "mock-judge" and r.correct is not None for r in load_rows(out))
    invoke("bench", "report", str(out))
    assert "SIMULATED" in (out / "report" / "report.md").read_text()
    assert (out / "report" / "friction.md").stat().st_size


def test_a_pause_hidden_by_noise_is_left_unknown_not_a_crash(tmp_path, monkeypatch):
    hidden = SimpleNamespace(
        start_s=0.1, end_s=1.1, inner_pauses_s=(), pause_before_s=None, pause_after_s=None
    )
    monkeypatch.setattr(bench_run, "measure_span", lambda *a: hidden)
    write_wav(tmp_path / "a.wav", np.zeros(16000, dtype=np.float32), 16000)
    span = SimpleNamespace(
        occurrence=0, span_index=0, target=SimpleNamespace(kind="code", rate_unit="digits_s"),
        char_start=0, char_end=4, units=4,
    )
    attempt = SimpleNamespace(
        scorecard=None, audio_path=tmp_path / "a.wav", plan=SimpleNamespace(spans=[span])
    )
    (score,) = bench_run._measure(attempt, object())
    assert score.pause_before_ms is None and score.pause_after_ms is None and score.rate is not None


def test_an_account_refusal_stops_the_run_and_is_not_recorded(tmp_path, engine, monkeypatch):
    attempt = SimpleNamespace(error="402: no credit", scorecard=None)
    assert bench_run._setup_failure(SimpleNamespace(attempts=[attempt])) == "402: no credit"
    attempt.error = "422: bad value"
    assert bench_run._setup_failure(SimpleNamespace(attempts=[attempt])) is None


def test_two_judge_models_need_a_choice_and_a_language_report(tmp_path, engine):
    out = tmp_path / "run"
    run(out, conditions=[Condition.level0], channels=[Channel.phone], items=1)
    (clip,) = bench_run.load_clips(out)
    said = tmp_path / "t.jsonl"
    said.write_text("".join(
        json.dumps({"id": clip, "model": m, "text": "x"}) + "\n" for m in ("big/whisper-v3", "indic-hi")
    ))
    with pytest.raises(ValueError, match="--model"):
        bench_run.score_from_transcripts(out, said, "judge")
    bench_run.score_from_transcripts(out, said, "judge", "indic")
    assert {r.recogniser for r in load_rows(out)} == {"judge:indic"}
    language = load_rows(out)[0].language
    assert write_report(out, tmp_path / "rep", languages=[language]).stat().st_size
    with pytest.raises(ValueError, match="no rows"):
        write_report(out, tmp_path / "rep2", languages=["gu-XX"])


def test_a_model_name_with_a_colon_stays_whole():
    ref = bench_run.vendor_ref("sarvam:bulbul:v3")
    assert (ref.model, ref.voice) == ("bulbul:v3", "default")
    ref = bench_run.vendor_ref("sarvam:bulbul:v4-flash:anand")
    assert (ref.model, ref.voice) == ("bulbul:v4-flash", "anand")
    assert bench_run.vendor_ref("elevenlabs").model == "eleven_v3"
    with pytest.raises(ValueError, match="no model"):
        bench_run.vendor_ref("sarvam:bulbul")


@pytest.mark.parametrize("failure", [OSError(28, "No space left on device"), sf.LibsndfileError(2)])
def test_a_storage_failure_stops_the_run_and_records_nothing(tmp_path, engine, monkeypatch, failure):
    def full(*a, **kw):
        engine.made.append(("paid",))
        raise failure

    works = engine.realise
    monkeypatch.setattr(engine, "realise", full)
    with pytest.raises(NotRun, match="could not read or write"):
        run(tmp_path, conditions=[Condition.level1], keep_failures=True)
    assert engine.made == [("paid",)]  # one paid call, not one per utterance and condition
    assert not load_rows(tmp_path) and not bench_run.read_jsonl(tmp_path / "traces.jsonl")
    monkeypatch.setattr(engine, "realise", works)
    run(tmp_path, conditions=[Condition.level1])
    assert all(r.error == UNSCORED for r in load_rows(tmp_path))


def test_a_store_that_cannot_save_an_answer_stops_the_run(tmp_path, monkeypatch):
    """The real realiser and cache, with a vendor that answers and a disk that is full."""
    from voice_ai.adapt import realise as realiser
    from voice_ai.cache.store import CacheStore
    from voice_ai.contracts import SynthResult
    from voice_ai.cost.guard import CostGuard

    calls = []

    class Vendor:
        name, models = "sarvam", ["bulbul:v3"]

        def estimate_cost(self, req):
            return 0.01

        def synth(self, req):
            calls.append(req.text)
            path = tmp_path / "answer.wav"
            write_wav(path, np.full(SR, 0.1, np.float32), SR)
            return SynthResult(request_hash="x", audio_path=path, sample_rate=SR, duration_s=1.0,
                               cost_estimate=0.01, status=SynthStatus.ok)

    def put(self, *a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(CacheStore, "put", put)
    monkeypatch.setattr(realiser, "_provider", lambda name, out_dir: Vendor())
    with pytest.raises(NotRun, match="No space left"):
        run_bench(
            [utterance("u0"), utterance("u1")], [VendorRef(provider="sarvam", model="bulbul:v3")],
            [Channel.phone], [Condition.level0, Condition.level1], LOOP, None, tmp_path / "run",
            store=CacheStore(tmp_path / "cache", "record"), guard=CostGuard(tmp_path / "ledger.jsonl"),
        )
    assert len(calls) == 1
    assert not load_rows(tmp_path / "run") and not bench_run.read_jsonl(tmp_path / "run" / "traces.jsonl")


def test_adaptive_can_start_at_level_1(tmp_path, engine, monkeypatch):
    seen = []
    adapt = engine.adapt

    def spy(u, context, **kw):
        seen.append((kw.get("only_plan") is not None, context.slow_pace, kw["budget"].max_attempts))
        return adapt(u, context, **kw)

    monkeypatch.setattr(engine, "adapt", spy)
    three = Budget(max_attempts=3)
    run(tmp_path, conditions=[Condition.redraw, Condition.adaptive], items=1, adaptive_start=Level.text,
        budget=three)
    # Only the adaptive arm starts higher, and level 0 is outside its three tries, as it is for redraw.
    assert sorted(seen) == [(False, True, 4), (True, False, 3)]
    with pytest.raises(ValueError, match="adaptive_start"):
        run(tmp_path, conditions=[Condition.adaptive], items=1, budget=three)


def test_every_benchmark_text_names_style_v1(tmp_path, monkeypatch):
    """The library's default is v3. The cached audio of the benchmark is of v1's texts."""
    named = []

    def spied(name, does):
        def call(*args, **kw):
            named.append((name, kw.get("style")))
            return does(*args, **kw)
        return call

    real = bench_run._engine()
    real.make_plan, real.adapt = spied("make_plan", real.make_plan), spied("adapt", real.adapt)
    monkeypatch.setattr(bench_run, "_engine", lambda: real)
    items, vendor = load("en-IN")[:1], bench_run.vendor_ref("synthetic")
    bench_run.ceiling(items, vendor, list(Condition))
    assert {n for n, _ in named} == {"make_plan"} and {s for _, s in named} == {"v1"}
    named.clear()
    run_bench(items, [vendor], [Channel.phone], [Condition.level1, Condition.redraw, Condition.adaptive],
              MockRecogniser("mock", seed=0), None, tmp_path, "test")  # fmt: skip
    assert {n for n, _ in named} == {"make_plan", "adapt"} and {s for _, s in named} == {"v1"}
    plans = [a["plan"] for line in bench_run.read_jsonl(tmp_path / "traces.jsonl")
             for a in line["trace"]["attempts"]]  # fmt: skip
    assert len(plans) >= 3 and not any("style" in p for p in plans)


def test_starting_at_level_1_changes_no_text():
    from voice_ai.adapt.capabilities import load_capabilities
    from voice_ai.adapt.models import ListenerContext

    caps = load_capabilities()
    for u in load("hi-IN")[:5]:
        a, b = (policy.make_plan(u, ListenerContext(slow_pace=slow), 1, caps, "sarvam", "bulbul:v3",
                                 style="v1")
                for slow in (False, True))
        assert (a.text, a.params, a.levers) == (b.text, b.params, b.levers)


def judge_copy(source: Path, folder: Path, name: str, heard: dict[str, str]) -> Path:
    """A copy of the run scored by one recogniser: `heard` gives its transcript by condition."""
    folder.mkdir()
    for f in source.glob("*.json*"):
        (folder / f.name).write_bytes(f.read_bytes())
    lines = [{"id": c["id"], "model": name, "text": heard[c["condition"]]}
             for c in load_clips(source).values() if c["condition"] in heard]
    (folder / "t.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    score_from_transcripts(folder, folder / "t.jsonl", name)
    return folder


def test_the_panel_needs_more_than_half_and_a_missing_answer_is_not_heard(tmp_path, engine):
    out = tmp_path / "run"
    arms = [Condition.level0, Condition.level1, Condition.adaptive]
    run(out, conditions=arms, channels=[Channel.phone], items=1)
    a = judge_copy(out, tmp_path / "a", "a", {"level0": RIGHT, "level1": RIGHT, "adaptive": RIGHT})
    b = judge_copy(out, tmp_path / "b", "b", {"level0": RIGHT, "level1": WRONG})
    with pytest.raises(ValueError, match="at least two"):
        score_panel(out, [a])
    count = score_panel(out, [a, b])
    assert count["scored"] == 6 and count["unanswered by b"] == 2
    got = {r.condition.value: r.correct for r in load_rows(out)}
    assert got == {"level0": True, "level1": False, "adaptive": False}  # a tie, and one answer of two

    c = judge_copy(out, tmp_path / "c", "c", {"level0": WRONG, "level1": RIGHT, "adaptive": WRONG})
    score_panel(out, [a, b, c])
    got = {r.condition.value: r.correct for r in load_rows(out)}
    assert got == {"level0": True, "level1": True, "adaptive": False}  # two of three; one of three

    text = write_report(out, out / "report").read_text("utf-8")
    assert "The panel and each recogniser alone" in text and "exploratory: level1 against level0" in text
    assert {r.recogniser for r in load_rows(out)} == {"panel"}


def test_a_text_only_run_refuses_and_reports_delivery_levers(tmp_path, engine, monkeypatch):
    seen = []
    adapt = engine.adapt

    def spy(u, context, **kw):
        seen.append((kw["max_level"], context.max_length_ratio))
        return adapt(u, context, **kw)

    monkeypatch.setattr(engine, "adapt", spy)
    with pytest.raises(ValueError, match="text_only"):
        run(tmp_path / "a", conditions=[Condition.level2], text_only=True)
    out = run(tmp_path / "b", conditions=[Condition.adaptive], items=1, text_only=True, length_cap=3.0)
    assert seen == [(Level.text, 3.0)] and bench_run.delivery_levers(out) == []

    line = json.loads((out / "traces.jsonl").read_text().splitlines()[-1])
    line["trace"]["attempts"][0]["plan"] |= {"level": 2, "params": {"pace": 0.7}}
    with (out / "traces.jsonl").open("a") as fh:
        fh.write(json.dumps(line) + "\n")
    assert len(bench_run.delivery_levers(out)) == 1
    with pytest.raises(RuntimeError, match="delivery lever"):
        run(out, conditions=[Condition.adaptive], items=1, text_only=True, length_cap=3.0)


def test_strict_scoring_is_asked_for_noted_and_not_mixed(tmp_path, engine, monkeypatch):
    out = tmp_path / "run"
    run(out, conditions=[Condition.level0], channels=[Channel.phone], items=1)
    asked = []
    monkeypatch.setattr(bench_run, "match", lambda *a, strict=False: (
        asked.append(strict), SimpleNamespace(found=not strict, heard=None, score=1.0))[1])
    a = judge_copy(out, tmp_path / "a", "a", {"level0": RIGHT})
    b = judge_copy(out, tmp_path / "b", "b", {"level0": RIGHT})
    assert not any(asked) and all(r.correct for r in load_rows(a))
    score_from_transcripts(a, a / "t.jsonl", "a", strict=True)
    assert any(asked) and not any(r.correct for r in load_rows(a))
    with pytest.raises(ValueError, match="strict matcher"):
        score_panel(out, [a, b])
    score_from_transcripts(b, b / "t.jsonl", "b", strict=True)
    score_panel(out, [a, b])
    assert "Matcher: strict." in write_report(out, out / "report").read_text("utf-8")


def test_a_difference_needs_the_interval_and_the_exact_test():
    from voice_ai.adapt.report import verdict

    assert verdict(4, 0, 0.01, 0.05) == "no difference"  # p = 0.125
    assert verdict(8, 0, 0.01, 0.05) == "gain" and verdict(0, 8, -0.05, -0.01) == "loss"
    assert verdict(8, 0, 0.0, 0.05) == "no difference"


def test_the_report_puts_costs_on_one_basis_and_counts_unanswered_clips(tmp_path, engine, monkeypatch):
    out = tmp_path / "run"
    adapt = engine.adapt

    def with_reference(u, context, **kw):
        """As the loop does from level 1: the plain clip is its attempt 0, untimed here."""
        trace = adapt(u, context, **kw).trace
        if kw.get("only_plan") is None:
            plain = engine._attempt(engine.make_plan(u, context, Level.default, None, "acme", "v1"),
                                    kw["out_dir"], 0).model_copy(update={"latency_ms": 0.0})
            trace = trace.model_copy(update={
                "attempts": [plain, trace.attempts[0].model_copy(update={"index": 1})], "chosen": 1})
        return SimpleNamespace(trace=trace)

    monkeypatch.setattr(engine, "adapt", with_reference)
    run(out, conditions=[Condition.level0, Condition.redraw, Condition.adaptive], channels=[Channel.phone])
    a = judge_copy(out, tmp_path / "a", "a", {"level0": RIGHT, "redraw": RIGHT, "adaptive": RIGHT})
    b = judge_copy(out, tmp_path / "b", "b", {"level0": RIGHT, "redraw": RIGHT})
    score_panel(out, [a, b])
    (out / "notes.md").write_text("## Notes\n\nMade on a Tuesday.\n")
    text = write_report(out, out / "report").read_text("utf-8")
    assert "Made on a Tuesday." in text.split("## Real rows")[0]
    costs = {line.split(" | ")[1]: line.split(" | ")[7] for line in text.splitlines()
             if line.startswith("| acme v1 | ") and "with audio" in line}
    assert costs == {"level0": "1.00", "redraw": "1.00", "adaptive": "1.00"}
    assert "Making it costs INR 1.00 for 2 utterances" in text and "leave out 2 utterances" in text
    assert "| b | acme v1 | adaptive | 0.0% (0/4) [0.0, 49.0] | 4 |" in text
    assert "`adaptive` 2, `redraw` 2" in text and "differs in 0 utterances" in text
