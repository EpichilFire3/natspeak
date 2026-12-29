"""The benchmark runner: make the audio, pass it through the channels, and score it now or later.

A run folder holds
- run.json      what was asked for, including the loop recogniser, so a later judge can be refused
- traces.jsonl  one line per vendor x condition x utterance: the attempts and the finished audio
- clips.jsonl   one line per channel-simulated clip: the finished audio it is made from and what it carries
- rows.jsonl    one BenchRow per span x condition x channel x vendor
- audio/finished/  one loudness-normalised 16-bit FLAC per utterance and condition: the chosen attempt
- work/         what the realiser and the loop write; each utterance's folder is removed once it is recorded

Nothing else holds audio, because disk is short. A channel clip is simulated from its finished file when it is
wanted (`clip_audio`, always the same samples), and a vendor's own answers stay in the cache.

Scoring is separable from running: `export_for_judge` hands the simulated clips to an outside judge and
`score_from_transcripts` reads its answers back. Until then a row carries `error=UNSCORED`, because a
BenchRow without a score must say why. Rerunning adds only what is missing. Design: docs/adapt-design.md,
section 7.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import numpy as np
import soundfile as sf

from natspeak.adapt.models import (
    TEXT_LEVERS,
    Attempt,
    BenchRow,
    Budget,
    Channel,
    Condition,
    Level,
    ListenerContext,
    Need,
    Plan,
    Recogniser,
    SpanScore,
    StopReason,
    Style,
    Trace,
    VendorRef,
    span_rate,
)
from natspeak.analysis.spans import measure_span
from natspeak.audio import read_wav, write_wav
from natspeak.bench.data import DATA_DIR, BenchItem
from natspeak.cache.store import OFFLINE_PROVIDERS, CacheDamaged, CacheStore
from natspeak.channel.sim import PRESETS, ChannelSpec, simulate
from natspeak.contracts.models import Timing, Utterance
from natspeak.cost.guard import LedgerError, OverBudget
from natspeak.providers._http import MissingKey
from natspeak.quality.loudness import normalise_loudness
from natspeak.text.entities import match

UNSCORED = "not scored yet"
# The texts of the runs on data/bench were made in style v1, and their audio is cached under them.
STYLE: Style = "v1"
ROOT = Path(__file__).resolve().parents[3]
# The voice a run is filed under when each line has its own; `record["line"]` has the real one.
BY_LINE = "by-line"
CONDITION_ORDER = list(Condition)
_OPEN_LOOP = {Condition.level1: Level.text, Condition.level2: Level.native, Condition.level3: Level.warp}
# The judge's line is not the loop's: other noise, and a seed per utterance (design, section 7).
SCORING_NOISE = "street"
CLEAN_SNR_DB = 40.0  # what a mock is told for a channel without noise
# Failures of our setup, not of the vendor. They stop the run; recording them would count them as wrong.
_STOP = (OverBudget, LedgerError, MissingKey, CacheDamaged)
_STORAGE = (OSError, sf.LibsndfileError)  # soundfile reports a failed write as a RuntimeError of its own
_UNSENT = ("not sent", "over budget")  # how the realiser words a cache miss, a missing key or a spend cap
_DEAF = ("recogniser", "recogniser_budget")  # the loop's checks when its speech-to-text call failed
_ACCOUNT = ("401:", "402:", "403:", "429:")  # bad key, no credit, rate limit: not a finding about the audio


class NotRun(RuntimeError):
    """A condition could not be run as designed. Nothing is recorded for it, so a rerun tries again."""


class LineCondition(StrEnum):
    """Lines a clip is only judged through. Audio is not made for them: the loop and the targets know no such
    line, so they are not in `Channel`."""

    phone_bad = "phone_bad"
    phone_quiet = "phone_quiet"


def line_condition(name: str) -> Channel | LineCondition:
    known = {c.value: c for kind in (Channel, LineCondition) for c in kind}
    if name not in known:
        raise ValueError(f"unknown channel {str(name)!r}; choose from {', '.join(known)}")
    return known[name]


class RunRow(BenchRow):
    channel: Channel | LineCondition


@dataclass(frozen=True)
class Line:
    """The narrator and vendor speed of one line, the same in every condition. None: the run's voice; no speed
    sent."""

    voice: str | None = None
    speed: float | None = None
    speed_param: str | None = None  # the vendor's name for it


def load_lines(folder: Path, language: str) -> list[BenchItem]:
    """One language of a set in the form of data/bench, with its tags."""
    path = Path(folder) / f"{language.split('-')[0]}.jsonl"
    if not path.exists():
        raise ValueError(f"{folder} has no {path.name}")
    return [BenchItem.model_validate_json(x) for x in path.read_text("utf-8").split("\n") if x.strip()]


def folder_name(folder: Path) -> str:
    """How run.json names a data folder: from the repo root where it is inside it."""
    folder = Path(folder).resolve()
    return folder.relative_to(ROOT).as_posix() if folder.is_relative_to(ROOT) else str(folder)


def _tag(item: Utterance, name: str) -> str:
    found = [t.partition(":")[2] for t in getattr(item, "tags", []) if t.startswith(f"{name}:")]
    if len(found) != 1:
        raise ValueError(f"{item.id} should have one {name!r} tag, not {len(found)}: the wrong data folder?")
    return found[0]


def _line_settings(
    items: Iterable[Utterance], vendor: VendorRef, caps: Any, voices: dict[str, list[str]], speeds: bool
) -> dict[str, Line]:
    """What each line's `voice:N` and `pace:X` tags ask for, checked before anything is bought."""
    out = {}
    for item in items:
        voice = speed = param = None
        if voices:
            slot, named = _tag(item, "voice"), voices.get(item.language, [])
            if not (slot.isdigit() and 1 <= int(slot) <= len(named)):
                raise ValueError(f"{item.id} wants voice {slot} of {item.language}: {len(named)} are named")
            voice = named[int(slot) - 1]
        if speeds:
            speed = float(_tag(item, "pace"))
            row = caps.lookup(vendor.provider, vendor.model, voice or vendor.voice, Need.request_pace)
            param = row.native
            if param is None:
                raise ValueError(f"{vendor.provider} {vendor.model} has no speed setting")
            if not (math.isfinite(speed) and (row.lo or 0) <= speed <= (row.hi or math.inf)):
                raise ValueError(f"{item.id} wants speed {speed}; {vendor.model} takes {row.lo} to {row.hi}")
        out[item.id] = Line(voice, speed, param)
    return out


def _setup_failure(trace: Trace) -> str | None:
    for a in trace.attempts:
        if a.error and a.error.startswith(_UNSENT + _ACCOUNT):
            return a.error
        for c in a.scorecard.checks if a.scorecard else []:
            if c.name in _DEAF and not c.passed:
                return f"the loop's recogniser failed: {c.detail}"
    return None


@dataclass
class Scored:
    heard_text: str
    model: str | None = None


# ---------------------------------------------------------------- files


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every whole line. The file is mended after a killed run, so that the next append starts a new line:
    a half-written last line is dropped, a whole one that lacks its newline gets it."""
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.split(b"\n")  # bytes: a cut can fall inside a character
    out, kept = [], []
    mend = bool(data) and not data.endswith(b"\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line.decode("utf-8")))
        except ValueError:
            if any(x.strip() for x in lines[i + 1 :]):
                raise ValueError(f"{path}: line {i + 1} is damaged") from None
            mend = True
            continue
        kept.append(line.decode("utf-8") + "\n")
    if mend:
        _write_text(path, "".join(kept))
    return out


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _dumps(records: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def _append(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(_dumps(records))


def load_rows(run_dir: Path) -> list[BenchRow]:
    return [RunRow.model_validate(r) for r in read_jsonl(Path(run_dir) / "rows.jsonl")]


def save_rows(run_dir: Path, rows: list[BenchRow]) -> None:
    _write_text(Path(run_dir) / "rows.jsonl", _dumps(r.model_dump(mode="json") for r in rows))


def load_meta(run_dir: Path) -> dict[str, Any]:
    path = Path(run_dir) / "run.json"
    if not path.exists():
        raise ValueError(f"{run_dir} is not a benchmark run: it has no run.json")
    return json.loads(path.read_text("utf-8"))


def clip_id(utterance_id: str, provider: str, model: str, voice: str, condition: str, channel: str) -> str:
    return "|".join((utterance_id, provider, model, voice, condition, channel))


def row_clip_id(row: BenchRow) -> str:
    return clip_id(row.utterance_id, row.provider, row.model, row.voice, row.condition, row.channel)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:20]


# ---------------------------------------------------------------- recognisers


def _plain_model(name: str | None) -> str:
    return (name or "").casefold().rsplit("/", 1)[-1]


def _identity(recogniser: Any) -> dict[str, Any]:
    return {
        "name": recogniser.name,
        "model": getattr(recogniser, "model", None),
        "simulated": bool(recogniser.simulated),
    }


def refuse_same(scorer_name: str, scorer_models: Iterable[str | None], loops: list[dict[str, Any]]) -> None:
    """The judge must not be the recogniser the loop optimised for, by name or by model."""
    models = {_plain_model(m) for m in scorer_models if m}
    for loop in loops:
        if scorer_name.casefold() == loop["name"].casefold():
            raise ValueError(f"the scorer {scorer_name!r} is the loop's recogniser; use another one")
        mine = _plain_model(loop.get("model"))
        if mine and mine in models:
            raise ValueError(f"the scorer runs {mine}, the model of the loop's recogniser {loop['name']!r}")


def scoring_spec(channel: Channel | LineCondition, utterance_id: str) -> ChannelSpec:
    """The channel a clip is judged through. Its seed follows the utterance alone: conditions stay paired."""
    spec = PRESETS[channel.value]
    seed = 1 + int(_digest(utterance_id)[:7], 16)
    if spec.noise != "none":
        return replace(spec, noise=SCORING_NOISE, seed=seed)
    return replace(spec, seed=seed)


def _transcribe(scorer: Recogniser, path: Path, clip: dict[str, Any], plan: Plan, first: bool) -> Scored:
    expect = getattr(scorer, "expect", None)
    if expect is not None:  # a mock: tell it the truth and the measured delivery
        spec = PRESETS[clip["channel"]]
        spans = [SpanScore.model_validate(s) for s in clip["spans"]]
        if first and plan.say_twice:  # the cut clip holds nothing of the second reading
            end = next(s.char_start for s in plan.spans if s.occurrence)
            once = [s for s in plan.spans if not s.occurrence]
            plan = plan.model_copy(update={"text": plan.text[:end], "spans": once, "say_twice": False})
        utterance = Utterance.model_validate(clip["utterance"])
        snr = CLEAN_SNR_DB if spec.snr_db is None else spec.snr_db
        expect(path, plan, spans, snr, utterance=utterance)
    t = scorer.transcribe(path, clip["language"])
    return Scored(t.text, t.model)


def _from_simulation(provider: str, condition: str, loops: Iterable[dict[str, Any]]) -> bool:
    """Whether the audio itself is simulated, whoever judges it: an offline voice, or a mock in the loop."""
    closed = condition in (Condition.adaptive, Condition.redraw)
    return provider in OFFLINE_PROVIDERS or (closed and any(x["simulated"] for x in loops))


def _score(
    row: BenchRow, value: str, first: Scored, full: Scored, name: str, simulated: bool, strict: bool = False
) -> BenchRow:
    """`simulated` is worked out afresh on every scoring. An unhandled span is wrong even if heard."""
    how = {"strict": True} if strict else {}
    found = match(row.kind, value, first.heard_text, row.language, **how)
    in_all = match(row.kind, value, full.heard_text, row.language, **how).found
    return RunRow.model_validate(
        row.model_dump()
        | {
            "correct": row.handled and found.found,
            "correct_full": row.handled and in_all,
            "transcript": first.heard_text,
            "heard": found.heard,
            "match_score": found.score,
            "recogniser": name,
            "simulated": simulated,
            "error": None,
        }
    )


def _score_clips(
    rows: list[BenchRow], clips: dict[str, dict], name: str, simulated: bool, loops: list[dict[str, Any]],
    heard: Callable[[dict[str, Any], bool], Scored | None], strict: bool = False,
) -> tuple[list[BenchRow], int]:
    """Fill every row whose clip has an answer. `heard(clip, first_reading)` gives None where it has none."""
    cache: dict[str, tuple[Scored | None, Scored | None]] = {}
    out, filled = [], 0
    for row in rows:
        clip = clips.get(row_clip_id(row))
        if clip is None:  # no audio: the row keeps its own error
            out.append(row)
            continue
        if clip["id"] not in cache:
            full = heard(clip, False)
            first = heard(clip, True) if clip.get("first_s") is not None else full
            cache[clip["id"]] = (first, full)
        first, full = cache[clip["id"]]
        if first is None or full is None:
            out.append(row)
            continue
        value = clip["utterance"]["spans"][row.span_index]["value"]
        source = clip.get("simulated")
        if source is None:  # a clip written before this was recorded
            source = _from_simulation(row.provider, row.condition, loops)
        out.append(_score(row, value, first, full, name, source or simulated, strict))
        filled += 1
    return out, filled


def load_clips(run_dir: Path) -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in read_jsonl(Path(run_dir) / "clips.jsonl")}


# ---------------------------------------------------------------- the other adapt modules


def _engine() -> SimpleNamespace:
    """The policy, realiser and loop, imported late: scoring and reporting do not need them."""
    from natspeak.adapt.capabilities import load_capabilities
    from natspeak.adapt.loop import adapt
    from natspeak.adapt.policy import make_plan
    from natspeak.adapt.realise import realise

    return SimpleNamespace(
        load_capabilities=load_capabilities, adapt=adapt, make_plan=make_plan, realise=realise
    )


def _level_of(condition: Condition, redraw_level: Level) -> Level:
    return redraw_level if condition is Condition.redraw else _OPEN_LOOP.get(condition, Level.default)


def _measure(attempt: Attempt, timing: Timing | None) -> list[SpanScore]:
    """Rate and pauses of each first reading, for attempts the loop did not evaluate (open loop)."""
    if attempt.scorecard and attempt.scorecard.spans:
        return attempt.scorecard.spans
    if timing is None or attempt.audio_path is None:
        return []
    audio, sr = read_wav(attempt.audio_path)
    out = []
    for s in attempt.plan.spans:
        if s.occurrence:
            continue
        score: dict[str, Any] = {"span_index": s.span_index, "kind": s.target.kind}
        try:
            m = measure_span(audio, sr, timing, s.char_start, s.char_end)
            for side, pause in (("before", m.pause_before_s), ("after", m.pause_after_s)):
                score[f"pause_{side}_ms"] = None if pause is None else pause * 1000  # None: noise hid it
            score |= {
                "rate": span_rate(s.units, m.start_s, m.end_s, m.inner_pauses_s),
                "rate_unit": s.target.rate_unit,
            }
        except ValueError:  # no timed word there, or no units: the rate stays unknown
            pass
        out.append(SpanScore(**score))
    return out


def _timing_gates(text_only: bool, adaptive_start: Level) -> bool:
    """Whether a missed rate or pause may fail an attempt, where the vendor's word times allow the check."""
    return not (text_only and adaptive_start is Level.text)


@dataclass
class _Job:
    """Everything one run shares."""

    engine: SimpleNamespace
    run_dir: Path
    context: ListenerContext
    budget: Budget
    redraw_level: Level
    loop_recogniser: Recogniser
    caps: Any
    store: Any
    guard: Any
    keep_failures: bool
    on_miss: str
    adaptive_start: Level = Level.default
    text_only: bool = False
    when_no_rephrase: str = "stop"
    style: Style = STYLE
    lines: dict[str, Line] | None = None

    def _line(self, utterance: Utterance) -> Line:
        return (self.lines or {}).get(utterance.id, Line())

    def _who(self, utterance: Utterance, vendor: VendorRef) -> dict[str, str]:
        voice = self._line(utterance).voice or vendor.voice
        return {"provider": vendor.provider, "model": vendor.model, "voice": voice}

    def open_loop(
        self, utterance: Utterance, vendor: VendorRef, condition: Condition, baseline_s: float | None,
        out_dir: Path,
    ) -> tuple[Trace, Timing | None]:
        """One level applied once, with no checks. Level 3 warps the level 1 reading."""
        who, line = self._who(utterance, vendor), self._line(utterance)
        attempts: list[Attempt] = []
        friction = []
        previous = None
        levels = [_level_of(condition, self.redraw_level)]
        if levels == [Level.warp]:
            levels = [Level.text, Level.warp]
        for level in levels:
            plan = self.engine.make_plan(
                utterance, self.context, level, self.caps, **who,
                baseline_s=None if level is Level.default else baseline_s, style=self.style,
            )
            sent = plan
            if line.speed not in (None, 1.0):
                # The line's speed belongs to the request, in both arms alike: it is no lever of the plan. A
                # plan of level 0 or 1 refuses a parameter, so the request goes out as level 2 and the attempt
                # keeps the plan it was made from. 1.0 is the vendor's default, so nothing is sent.
                sent = plan.model_copy(
                    update={"level": Level.native, "params": {line.speed_param: line.speed}}
                )
            attempt, timing, events = self.engine.realise(
                sent, utterance, **who, caps=self.caps, attempt_index=len(attempts), out_dir=out_dir,
                store=self.store, guard=self.guard, previous=previous,
            )
            if sent is not plan:
                attempt = attempt.model_copy(update={"plan": plan})
            attempts.append(attempt)
            if line.voice:  # filed under the run's voice, as its rows are, so that the report finds them
                events = [e.model_copy(update={"voice": vendor.voice}) for e in events]
            friction += events
            previous = (attempt, timing)
            if attempt.audio_path is None:
                break
        ok = attempts[-1].audio_path is not None
        trace = Trace(
            utterance_id=utterance.id, context=self.context, attempts=attempts, friction=friction, **who,
            chosen=len(attempts) - 1 if ok else None,
            stop_reason=StopReason.no_more_levers if ok else StopReason.failed,
        )
        return trace, previous[1]

    def closed_loop(
        self, utterance: Utterance, vendor: VendorRef, condition: Condition, baseline_s: float | None,
        out_dir: Path,
    ) -> Trace:
        who = self._who(utterance, vendor)
        only, context, budget = None, self.context, self.budget
        if condition is Condition.adaptive and self.adaptive_start is Level.text:
            # `slow_pace` is the loop's own way to start a rung up. It changes no level 1 text or parameter.
            context = context.model_copy(update={"slow_pace": True})
            # Level 0 is only the length reference then. Redraw also makes it outside its budget.
            budget = budget.model_copy(update={"max_attempts": budget.max_attempts + 1})
        if condition is Condition.redraw:
            # The adaptive arm's `slow_pace` leaves its rate and pause targets "assumed": they gate nothing.
            # In a words-only run the redraw plan is made the same way, so both arms have the same gates.
            how = {} if _timing_gates(self.text_only, self.adaptive_start) else {"slow_pace": True}
            only = self.engine.make_plan(
                utterance, self.context.model_copy(update=how), self.redraw_level, self.caps, **who,
                baseline_s=baseline_s, style=self.style,
            )
        return self.engine.adapt(
            utterance, context, **who, caps=self.caps, recogniser=self.loop_recogniser,
            budget=budget, out_dir=out_dir, store=self.store, guard=self.guard, only_plan=only,
            on_readback_miss=self.on_miss, max_level=Level.text if self.text_only else None,
            when_no_rephrase=self.when_no_rephrase, style=self.style,
        ).trace

    def unit(
        self, utterance: Utterance, vendor: VendorRef, condition: Condition, baseline_s: float | None
    ) -> dict[str, Any]:
        """Make one utterance's audio for one condition and return its traces.jsonl record."""
        name = _digest("|".join((utterance.id, vendor.provider, vendor.model, vendor.voice, condition)))
        record: dict[str, Any] = {
            "utterance_id": utterance.id, "provider": vendor.provider, "model": vendor.model,
            "voice": vendor.voice, "condition": condition.value, "language": utterance.language,
            "trace": None, "finished": None, "error": None, "spans": [], "handled": {},
            "repeat_start_s": None, "duration_s": None, "say_twice": False,
            "simulated": _from_simulation(vendor.provider, condition, [_identity(self.loop_recogniser)]),
        }
        if self.lines is not None:
            line = self._line(utterance)
            record["line"] = {
                "voice": line.voice or vendor.voice, "speed": line.speed, "param": line.speed_param,
            }
        out_dir = self.run_dir / "work" / name
        try:
            return self._record(record, utterance, vendor, condition, baseline_s, out_dir, name)
        finally:  # every attempt's audio: only the chosen one is kept, under audio/finished
            shutil.rmtree(out_dir, ignore_errors=True)

    def _record(
        self, record: dict[str, Any], utterance: Utterance, vendor: VendorRef, condition: Condition,
        baseline_s: float | None, out_dir: Path, name: str,
    ) -> dict[str, Any]:
        try:
            if condition in (Condition.adaptive, Condition.redraw):
                trace = self.closed_loop(utterance, vendor, condition, baseline_s, out_dir)
                timing = None
            else:
                trace, timing = self.open_loop(utterance, vendor, condition, baseline_s, out_dir)
        except _STOP:
            raise
        except _STORAGE as e:  # a full disk, not a finding: the next answer would be paid for and lost too
            raise NotRun(
                f"{utterance.id}, {vendor.provider}, {condition.value}: could not read or write a file, "
                f"{type(e).__name__}: {e}"
            ) from e
        except (ValueError, RuntimeError) as e:
            record["error"] = f"{type(e).__name__}: {e}"
            return record
        why = _setup_failure(trace)
        if why and not self.keep_failures:
            raise NotRun(f"{utterance.id}, {vendor.provider}, {condition.value}: {why}")
        record["trace"] = trace.model_dump(mode="json")
        if condition is Condition.adaptive and self.when_no_rephrase != "stop":  # absent: "stop"
            from natspeak.adapt.loop import redraws

            record |= {"when_no_rephrase": self.when_no_rephrase, "redraws": redraws(trace)}
        chosen = None if trace.chosen is None else trace.attempts[trace.chosen]
        if chosen is None:
            last = trace.attempts[-1] if trace.attempts else None
            said = f"{last.status.value}: {last.error or 'no audio'}" if last else "no attempt was made"
            record["error"] = said
            return record
        audio, sr = read_wav(chosen.audio_path)
        finished = Path("audio") / "finished" / f"{name}.flac"
        _write_flac(self.run_dir / finished, normalise_loudness(audio, sr), sr)
        record |= {
            "finished": str(finished),
            "duration_s": len(audio) / sr,
            "say_twice": chosen.plan.say_twice,
            "repeat_start_s": chosen.repeat_start_s,
            "spans": [s.model_dump(mode="json") for s in _measure(chosen, timing)],
            "handled": {str(s.span_index): s.handled for s in chosen.plan.spans if not s.occurrence},
        }
        return record


def _totals(record: dict[str, Any]) -> dict[str, Any]:
    """What the whole utterance took under this condition."""
    if not record["trace"]:
        return {"cost_inr": 0.0, "latency_ms": 0.0, "attempts": 0, "draws": 0}
    trace = Trace.model_validate(record["trace"])
    tries = trace.attempts
    cost = sum(x.total_cost_inr for x in tries)
    latency = sum(x.latency_ms + (x.scorecard.stt_latency_ms if x.scorecard else 0) for x in tries)
    if record["condition"] in ("adaptive", "redraw"):
        count, draws = len(tries), sum(x.audio_path is not None for x in tries)
    else:
        count, draws = 1, int(trace.chosen is not None)
        if len(tries) > 1:  # level 3: the earlier request was needed, and is billed once
            last = tries[-1]
            reused = last.cost_inr == 0
            cost = tries[0].total_cost_inr if reused else last.total_cost_inr
            latency = last.latency_ms + (tries[0].latency_ms if reused else 0)
    return {"cost_inr": cost, "latency_ms": latency, "attempts": count, "draws": draws}


def _write_flac(path: Path, audio: np.ndarray, sr: int) -> None:
    """16-bit FLAC, through a temporary file so that no reader sees half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    sf.write(tmp, np.clip(audio, -1.0, 32767 / 32768), sr, format="FLAC", subtype="PCM_16")
    os.replace(tmp, path)


def _make_clip(
    record: dict[str, Any], utterance: Utterance, channel: Channel | LineCondition
) -> dict[str, Any]:
    cid = clip_id(utterance.id, record["provider"], record["model"], record["voice"], record["condition"],
                  channel.value)
    return {
        "id": cid, "source": record["finished"],
        "first_s": record["repeat_start_s"] if record["say_twice"] else None,
        "utterance_id": utterance.id, "language": utterance.language, "channel": channel.value,
        "condition": record["condition"], "provider": record["provider"],
        "simulated": record.get("simulated"),
        "spans": record["spans"], "utterance": utterance.model_dump(mode="json", exclude={"tags"}),
    }


def clip_audio(run_dir: Path, clip: dict[str, Any], first: bool = False) -> tuple[np.ndarray, int]:
    """A clip as the judge hears it: the finished audio through its channel. `first`: the first reading alone,
    where there is a second."""
    audio, sr = read_wav(Path(run_dir) / clip["source"])
    heard, rate = simulate(audio, sr, scoring_spec(line_condition(clip["channel"]), clip["utterance_id"]))
    if first and clip["first_s"] is not None:  # the simulator removes its own delay: the same time cuts
        heard = heard[: round(clip["first_s"] * rate)]
    return heard, rate


# ---------------------------------------------------------------- the run


def _possible(conditions: list[Condition], vendor: VendorRef, redraw_level: Level) -> list[Condition]:
    """The conditions a vendor can be run in: warp needs word times it may not return."""
    from natspeak.adapt.policy import can_warp

    if can_warp(vendor.provider):
        return conditions
    return [c for c in conditions if _level_of(c, redraw_level) is not Level.warp]


def run_bench(
    items: list[Utterance],
    vendors: list[VendorRef],
    channels: list[Channel | LineCondition],
    conditions: list[Condition],
    loop_recogniser: Recogniser,
    scorer: Recogniser | None,
    out_dir: Path,
    split: str = "test",
    *,
    caps: Any = None,
    store: CacheStore | None = None,
    guard: Any = None,
    budget: Budget | None = None,
    synth_channel: Channel | None = None,
    redraw_level: Level = Level.text,
    retry_errors: bool = False,
    keep_failures: bool = False,
    adaptive_start: Level = Level.default,
    length_cap: float | None = None,
    text_only: bool = False,
    when_no_rephrase: str = "stop",
    style: Style = STYLE,
    data: Path = DATA_DIR,
    line_voices: dict[str, list[str]] | None = None,
    line_speeds: bool = False,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Run what is missing from `out_dir` and return it. With `scorer=None` rows are left unscored.

    A cache miss, a missing key, a spend cap, an account refusal (401, 402, 403, 429) or a failed loop
    recogniser raises `NotRun`, unless
    `keep_failures` records the condition as it came out. A file that cannot be read or written always raises
    it. `retry_errors` redoes conditions that gave no audio.

    `length_cap` replaces the context's (audio longer than that many times level 0 fails a gate). `text_only`
    keeps every delivery lever off whichever gate fails, and checks that at the end. With `adaptive_start=1`
    too, rate and pause checks are reported but fail no attempt in either arm (run.json, "timing_gates").

    `adaptive_start=Level.text` puts the level 1 reading to the loop's recogniser first. Level 0 is still
    made, as the length reference and the fallback, on top of `budget.max_attempts`, as it is for `redraw`.

    `when_no_rephrase="redraw"` lets adaptive draw its last plan again where it has no other (`adapt.loop`);
    each such attempt and its reason is under "redraws" in its traces.jsonl line.

    Audio is made once per vendor, condition and utterance, with the targets of `synth_channel`
    (`phone_noisy` when it is one of the channels), then judged through every channel.

    `style` is how level 1 and above word a value; `data` only names the folder the items came from.
    `line_voices` (language -> the names of voice slots 1, 2, ...) and `line_speeds` take the narrator and the
    vendor's speed from each item's `voice:N` and `pace:X` tags, the same in every condition. With line voices
    the rows are filed under the voice "by-line". Speeds are for level0 and level1 only, and are the one
    delivery setting `text_only` lets through: items without the tag (data/bench has none) are refused.
    """
    if split not in ("dev", "test"):
        raise ValueError(f"split must be dev or test, not {split!r}")
    if when_no_rephrase not in ("stop", "redraw"):
        raise ValueError(f"when_no_rephrase must be stop or redraw, not {when_no_rephrase!r}")
    if len({u.id for u in items}) != len(items):
        raise ValueError("utterance ids must be unique")
    if text_only and (redraw_level > Level.text or {Condition.level2, Condition.level3} & set(conditions)):
        raise ValueError("text_only leaves out level2, level3 and a redraw level above 1")
    listener = ListenerContext(channel=Channel.phone)  # for its default length cap
    length_cap = length_cap or listener.max_length_ratio
    if adaptive_start not in (Level.default, Level.text):
        raise ValueError("adaptive starts at level 0 or 1")
    loop = _identity(loop_recogniser)
    if scorer is not None:
        refuse_same(scorer.name, [getattr(scorer, "model", None)], [loop])
    channels = [line_condition(c) for c in channels]
    conditions = sorted({Condition(c) for c in conditions}, key=CONDITION_ORDER.index)
    if style not in get_args(Style):
        raise ValueError(f"style is one of {', '.join(get_args(Style))}, not {style!r}")
    caps = _engine().load_capabilities() if caps is None else caps
    lines = None
    if line_voices or line_speeds:
        if len(vendors) != 1:
            raise ValueError("voices and speeds from the lines go with one vendor a run")
        if line_voices and vendors[0].voice != "default":
            raise ValueError(f"the voice is given twice: {vendors[0].voice}, and one for each line")
        if line_speeds and not set(conditions) <= {Condition.level0, Condition.level1}:
            raise ValueError("speeds from the lines go with level0 and level1 only")
        lines = _line_settings(items, vendors[0], caps, line_voices or {}, line_speeds)
        if line_voices:
            vendors = [vendors[0].model_copy(update={"voice": BY_LINE})]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if synth_channel is None:
        made_for = [c for c in channels if isinstance(c, Channel)] or [Channel.phone]
        synth_channel = Channel.phone_noisy if Channel.phone_noisy in made_for else made_for[0]
    budget = budget or Budget()
    from natspeak.adapt.policy import readback_setting

    on_miss = readback_setting()  # config/adapt_targets.yaml; one run uses one

    meta_path = out_dir / "run.json"
    source = {"style": style, "data": folder_name(data), "line_voices": line_voices or {},
              "line_speeds": line_speeds}
    meta = load_meta(out_dir) if meta_path.exists() else source | {
        "run_id": uuid.uuid4().hex[:10], "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": split, "synth_channel": synth_channel.value, "redraw_level": int(redraw_level),
        "budget": budget.model_dump(), "loop_recognisers": [], "on_readback_miss": on_miss,
        "adaptive_start": int(adaptive_start), "length_cap": length_cap, "text_only": text_only,
        "when_no_rephrase": when_no_rephrase, "timing_gates": _timing_gates(text_only, adaptive_start),
    }
    fixed = source | {"split": split, "synth_channel": synth_channel.value, "redraw_level": int(redraw_level),
             "budget": budget.model_dump(), "on_readback_miss": on_miss,
             "adaptive_start": int(adaptive_start), "length_cap": length_cap, "text_only": text_only,
             "when_no_rephrase": when_no_rephrase,
             "timing_gates": _timing_gates(text_only, adaptive_start)}
    meta.setdefault("on_readback_miss", "slow")  # a folder from before the setting existed slowed on a miss
    meta = {"adaptive_start": 0, "length_cap": listener.max_length_ratio, "text_only": False,
            "when_no_rephrase": "stop", "timing_gates": True, "style": STYLE, "data": folder_name(DATA_DIR),
            "line_voices": {}, "line_speeds": False} | meta
    for key, value in fixed.items():
        if meta[key] != value:
            raise ValueError(f"{out_dir} was run with {key}={meta[key]!r}, not {value!r}; use another folder")
    if loop not in meta["loop_recognisers"]:
        meta["loop_recognisers"].append(loop)
    if scorer is not None:  # and against every loop recogniser this folder has seen
        refuse_same(scorer.name, [getattr(scorer, "model", None)], meta["loop_recognisers"])
    _write_text(meta_path, json.dumps(meta, indent=2) + "\n")

    rows = load_rows(out_dir)
    records = {_unit_key(r): r for r in read_jsonl(out_dir / "traces.jsonl")}
    if retry_errors:
        bad = {k for k, r in records.items() if r["error"]}
        if bad:
            records = {k: r for k, r in records.items() if k not in bad}
            rows = [r for r in rows if (r.utterance_id, r.provider, r.model, r.voice, r.condition) not in bad]
            _write_text(out_dir / "traces.jsonl", _dumps(records.values()))
            save_rows(out_dir, rows)
    have = {(row_clip_id(r), r.span_index) for r in rows}
    clips = load_clips(out_dir)

    engine = _engine()
    job = _Job(
        engine, out_dir, ListenerContext(channel=synth_channel, max_length_ratio=length_cap), budget,
        redraw_level, loop_recogniser,
        caps, store, guard, keep_failures, on_miss, adaptive_start, text_only, when_no_rephrase, style, lines,
    )

    mixed = [v.provider for v in vendors if v.provider not in OFFLINE_PROVIDERS]
    if progress and mixed and loop["simulated"] and {Condition.adaptive, Condition.redraw} & set(conditions):
        progress(
            f"warning: {', '.join(mixed)} with a simulated loop recogniser: adaptive and redraw rows will be "
            "marked simulated and reported apart from the real rows, so they cannot be compared with level0"
        )

    for vendor in vendors:
        who = (vendor.provider, vendor.model, vendor.voice)
        run_here = _possible(conditions, vendor, redraw_level)
        if progress and run_here != conditions:
            left = ", ".join(c.value for c in conditions if c not in run_here)
            progress(f"{vendor.provider}: {left} left out: no word times to warp with, forced_aligner off")
        for utterance in items:
            missing = {
                c: [ch for ch in channels
                    if any((clip_id(utterance.id, *who, c, ch), i) not in have
                           for i in range(len(utterance.spans)))]
                for c in run_here
            }
            if not any(missing.values()):
                continue

            def record_of(condition: Condition, baseline_s: float | None) -> dict[str, Any]:
                key = (utterance.id, *who, condition.value)  # noqa: B023
                if key not in records:
                    records[key] = job.unit(utterance, vendor, condition, baseline_s)  # noqa: B023
                    _append(out_dir / "traces.jsonl", [records[key]])
                return records[key]

            # Level 0 comes first: it is the length reference for every other condition.
            base = record_of(Condition.level0, None)
            baseline_s = base["duration_s"]

            for condition, wanted in missing.items():
                if not wanted:
                    continue
                record = record_of(condition, baseline_s)
                totals = _totals(record)
                new: list[BenchRow] = []
                for channel in wanted:
                    cid = clip_id(utterance.id, *who, condition, channel)
                    clip = clips.get(cid)
                    if record["finished"] and clip is None:
                        clip = clips[cid] = _make_clip(record, utterance, channel)
                        _append(out_dir / "clips.jsonl", [clip])
                    simulated = record.get("simulated")
                    if simulated is None:
                        simulated = _from_simulation(vendor.provider, condition, [loop])
                    batch = [
                        RunRow(
                            run_id=meta["run_id"], utterance_id=utterance.id, language=utterance.language,
                            scenario=utterance.scenario, **vendor.model_dump(), channel=channel,
                            condition=condition, span_index=i, kind=span.kind,
                            handled=record["handled"].get(str(i), True), correct=None, split=split,
                            simulated=simulated, duration_s=record["duration_s"],
                            baseline_duration_s=baseline_s, say_twice=record["say_twice"],
                            error=record["error"] if clip is None else UNSCORED, **totals,
                        )
                        for i, span in enumerate(utterance.spans)
                        if (cid, i) not in have
                    ]
                    if clip is not None and scorer is not None:
                        batch = _score_live(out_dir, batch, {cid: clip}, scorer, records, progress)[0]
                    new += batch
                _append(out_dir / "rows.jsonl", [r.model_dump(mode="json") for r in new])
                have |= {(row_clip_id(r), r.span_index) for r in new}
            if progress:
                progress(f"{vendor.provider} {utterance.id} done")
    _fill_baselines(out_dir, records)
    if text_only and (used := delivery_levers(out_dir)):
        raise RuntimeError(f"a delivery lever was used in a text-only run: {'; '.join(used[:5])}")
    return out_dir


def delivery_levers(run_dir: Path) -> list[str]:
    """Every attempt that asked for more than other words: a level above 1, a vendor parameter or a lever."""
    out = []
    for record in read_jsonl(Path(run_dir) / "traces.jsonl"):
        for a in Trace.model_validate(record["trace"]).attempts if record["trace"] else []:
            levers = [u.lever.value for u in a.plan.levers if u.lever not in TEXT_LEVERS]
            if a.plan.level > Level.text or a.plan.params or levers:
                out.append(f"{record['utterance_id']} {record['condition']} attempt {a.index}: level "
                           f"{int(a.plan.level)}, {a.plan.params}, {levers}")
    return out


def _fill_baselines(run_dir: Path, records: dict[tuple, dict]) -> None:
    """Rows made while level0 had no audio get their length reference once a retry has made it."""
    rows = load_rows(run_dir)
    changed = False
    for i, r in enumerate(rows):
        base = records.get((r.utterance_id, r.provider, r.model, r.voice, Condition.level0.value))
        if r.baseline_duration_s is None and base and base["duration_s"] is not None:
            rows[i] = r.model_copy(update={"baseline_duration_s": base["duration_s"]})
            changed = True
    if changed:
        save_rows(run_dir, rows)


def _unit_key(record: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return tuple(record[k] for k in ("utterance_id", "provider", "model", "voice", "condition"))


def _score_live(
    run_dir: Path, rows: list[BenchRow], clips: dict[str, dict], scorer: Recogniser,
    records: dict[tuple, dict], progress: Callable[[str], None] | None,
) -> tuple[list[BenchRow], int]:
    def heard(clip: dict[str, Any], first: bool) -> Scored | None:
        key = tuple(clip["id"].split("|")[:5])
        trace = records[key]["trace"]
        plan = Plan.model_validate(trace["attempts"][trace["chosen"]]["plan"])
        cut = first and clip["first_s"] is not None
        path = Path(scratch) / f"{_digest(clip['id'])}{'_first' if cut else ''}.wav"
        try:
            write_wav(path, *clip_audio(run_dir, clip, cut))
            answer = _transcribe(scorer, path, clip, plan, first)
        except (ValueError, RuntimeError, OSError, LookupError) as e:  # rate limits, caps, a cache miss
            if progress:
                progress(f"not scored, {clip['id']}: {type(e).__name__}: {e}")
            return None
        refuse_same(scorer.name, [answer.model], load_meta(run_dir)["loop_recognisers"])
        return answer

    loops = load_meta(run_dir)["loop_recognisers"]
    with tempfile.TemporaryDirectory(dir=run_dir, prefix=".scoring-") as scratch:  # gone once scored
        return _score_clips(rows, clips, scorer.name, bool(scorer.simulated), loops, heard)


def score_live(
    run_dir: Path, scorer: Recogniser, progress: Callable[[str], None] | None = None
) -> tuple[int, int]:
    """Score the rows still unscored with a recogniser. Returns (rows filled, rows still unscored)."""
    run_dir = Path(run_dir)
    refuse_same(scorer.name, [getattr(scorer, "model", None)], load_meta(run_dir)["loop_recognisers"])
    rows = load_rows(run_dir)
    todo = [i for i, r in enumerate(rows) if r.error == UNSCORED]
    records = {_unit_key(r): r for r in read_jsonl(run_dir / "traces.jsonl")}
    clips = load_clips(run_dir)
    filled = 0
    # One clip at a time, saved as we go: a rate limit half way keeps what was paid for.
    by_clip: dict[str, list[int]] = {}
    for i in todo:
        by_clip.setdefault(row_clip_id(rows[i]), []).append(i)
    for indexes in by_clip.values():
        done, n = _score_live(run_dir, [rows[i] for i in indexes], clips, scorer, records, progress)
        for i, row in zip(indexes, done, strict=True):
            rows[i] = row
        if n:
            filled += n
            save_rows(run_dir, rows)
    return filled, sum(r.error == UNSCORED for r in rows)


# ---------------------------------------------------------------- the outside judge


def export_for_judge(run_dir: Path, out_dir: Path) -> Path:
    """Make every simulated clip, as a 16-bit mono WAV, and a manifest.jsonl of id, path and language. This is
    the one place the channel copies are written to disk: delete the folder once the judge has answered.

    Audio of a `say_twice` attempt has a second entry, id ending in "|first": the first reading alone.
    Only those three fields are written, so no reference value leaves with the audio.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    entries = []
    for clip in load_clips(run_dir).values():
        pairs = [(clip["id"], False)]
        if clip["first_s"] is not None:
            pairs.append((f"{clip['id']}|first", True))
        for cid, first in pairs:
            name = f"audio/{_digest(cid)}.wav"
            audio, sr = clip_audio(run_dir, clip, first)
            peak = float(np.abs(audio).max(initial=0.0))
            if peak > 0.999:  # noise on top of speech can pass full scale: scale, never clip
                audio = audio * (0.999 / peak)
            (out_dir / "audio").mkdir(parents=True, exist_ok=True)
            sf.write(out_dir / name, audio, sr, subtype="PCM_16")
            entries.append({"id": cid, "path": name, "language": clip["language"]})
    if not entries:
        raise ValueError(f"{run_dir} has no clips to export")
    manifest = out_dir / "manifest.jsonl"
    _write_text(manifest, _dumps(entries))
    return manifest


def score_from_transcripts(
    run_dir: Path, transcripts_jsonl: Path, scorer_name: str, model: str | None = None, strict: bool = False
) -> tuple[int, int]:
    """Score rows from a judge's {id, model, text} lines. Returns (rows filled, rows still unscored).

    Rows the file does not cover keep what they had. A second call with another judge rescores.
    A file with several models' transcripts of one clip (the Kaggle judge writes one per engine) needs
    `model`, part of the name of the one to score; it is then recorded as "<scorer_name>:<model>".
    `strict`: a time needs its half of the day and a date its month (`entities.match`); noted in run.json.
    """
    run_dir = Path(run_dir)
    loops = load_meta(run_dir)["loop_recognisers"]
    lines = read_jsonl(Path(transcripts_jsonl))
    if model is not None:
        lines = [t for t in lines if model.casefold() in str(t.get("model", "")).casefold()]
        scorer_name = f"{scorer_name}:{model}"
    answers = {t["id"]: t for t in lines}
    if len(answers) < len({(t["id"], t.get("model")) for t in lines}):
        names = ", ".join(sorted({str(t.get("model")) for t in lines}))
        raise ValueError(f"the transcripts hold several models per clip ({names}); name one with --model")
    refuse_same(scorer_name, {t.get("model") for t in answers.values()}, loops)

    def heard(clip: dict[str, Any], first: bool) -> Scored | None:
        cid = f"{clip['id']}|first" if first and clip["first_s"] is not None else clip["id"]
        t = answers.get(cid)
        return None if t is None else Scored(t["text"], t.get("model"))

    rows, filled = _score_clips(load_rows(run_dir), load_clips(run_dir), scorer_name, False, loops, heard,
                                strict)
    if not filled:
        raise ValueError(f"no transcript in {transcripts_jsonl} matches a clip of {run_dir}")
    meta = load_meta(run_dir) | {"strict_match": strict}
    _write_text(run_dir / "run.json", json.dumps(meta, indent=2) + "\n")
    save_rows(run_dir, rows)
    return filled, sum(r.error == UNSCORED for r in rows)


def score_panel(run_dir: Path, judged: list[Path]) -> dict[str, int]:
    """Score `run_dir` by a majority of recognisers, each of which has scored its own copy of the run.

    A recogniser sits on the panel for a language if it scored any row in it. A span is heard when more than
    half of them matched it: a tie is not heard, and a member's missing answer is a vote against. Returns the
    rows scored, the rows with no audio, and per member the rows it left unanswered.
    """
    run_dir = Path(run_dir)
    members: dict[str, dict[tuple[str, int], BenchRow]] = {}
    stricts: set[bool] = set()
    for folder in judged:
        if load_meta(folder)["run_id"] != load_meta(run_dir)["run_id"]:
            raise ValueError(f"{folder} is not a copy of {run_dir}")
        stricts.add(load_meta(folder).get("strict_match", False))
        scored = [r for r in load_rows(folder) if r.recogniser]
        names = {r.recogniser for r in scored}
        if len(names) != 1:
            raise ValueError(f"{folder} should hold one recogniser's scores, not {sorted(names)}")
        name = names.pop()
        if name in members:
            raise ValueError(f"{name} is given twice")
        members[name] = {(row_clip_id(r), r.span_index): r for r in scored}
    if len(members) < 2:
        raise ValueError("a panel needs at least two recognisers")
    if len(stricts) > 1:
        raise ValueError("some members were scored with the strict matcher and some without")
    seats = {name: {r.language for r in rows.values()} for name, rows in members.items()}
    clips = load_clips(run_dir)
    out, count = [], {"scored": 0, "no audio": 0} | {f"unanswered by {n}": 0 for n in members}
    for row in load_rows(run_dir):
        key = (row_clip_id(row), row.span_index)
        if key[0] not in clips:
            count["no audio"] += 1
            out.append(row)
            continue
        votes = {n: members[n].get(key) for n in members if row.language in seats[n]}
        if not votes:
            raise ValueError(f"no recogniser scored {row.language}")
        for name, vote in votes.items():
            count[f"unanswered by {name}"] += vote is None
        given = {n: v for n, v in votes.items() if v is not None}

        def majority(field: str, given: dict = given, seats_here: int = len(votes)) -> bool:
            return 2 * sum(getattr(v, field) is True for v in given.values()) > seats_here

        out.append(RunRow.model_validate(row.model_dump() | {
            "correct": majority("correct"), "correct_full": majority("correct_full"),
            "transcript": " / ".join(f"{n}: {v.transcript if v else '(no answer)'}"
                                     for n, v in votes.items()),
            "heard": " / ".join(f"{n}: {(v.heard if v else None) or '-'}" for n, v in votes.items()),
            "match_score": None, "recogniser": "panel", "error": None,
            "simulated": any(v.simulated for v in given.values()) or bool(clips[key[0]].get("simulated")),
        }))
        count["scored"] += 1
    save_rows(run_dir, out)
    meta = load_meta(run_dir) | {
        "panel": {n: str(f) for n, f in zip(members, judged, strict=True)}, "strict_match": stricts.pop(),
    }
    _write_text(run_dir / "run.json", json.dumps(meta, indent=2) + "\n")
    return count


# ---------------------------------------------------------------- the ceiling, before paying


def ceiling(
    items: list[Utterance], vendor: VendorRef, conditions: list[Condition], *, max_attempts: int = 5,
    redraw_level: Level = Level.text, synth_channel: Channel = Channel.phone_noisy, caps: Any = None,
    adaptive_start: Level = Level.default, style: Style = STYLE,
) -> dict[str, float]:
    """The most a run into an empty cache can bill, from the plans the policy makes. No vendor is called.

    Speech: each open-loop plan once (level 3 reuses level 1's audio), then for `adaptive` and `redraw` up
    to `max_attempts - 1` further requests of the longest plan. Loop speech-to-text: `max_attempts` clips
    for each of the two, at 10 characters a second (an assumption, set to err upwards).
    """
    engine = _engine()
    conditions = _possible(conditions, vendor, redraw_level)
    caps = engine.load_capabilities() if caps is None else caps
    context = ListenerContext(channel=synth_channel)
    who = {"provider": vendor.provider, "model": vendor.model, "voice": vendor.voice}
    chars, seconds, clips = 0, 0.0, 0
    for u in items:
        def plan(level: Level, say_twice: int | None = None, form: int = 0, u: Utterance = u) -> str:
            forms = dict.fromkeys(range(len(u.spans)), form)
            return engine.make_plan(
                u, context, level, caps, **who, say_twice=say_twice, forms=forms, style=style
            ).text

        texts = {level: plan(level) for level in Level}
        # A retry may say any span another way (a span with fewer forms keeps its last one) or say one twice.
        longest = max(
            [
                *texts.values(),
                *(plan(level, form=f) for level in (Level.text, Level.native) for f in range(1, 3)),
                *(plan(Level.text, i, f) for i in range(len(u.spans)) for f in range(3)),
            ],
            key=len,
        )
        billed = {Level.default}  # level 0 is always made: it is the length reference
        for c in conditions:
            if c in _OPEN_LOOP:
                billed.add(Level.text if c is Condition.level3 else _OPEN_LOOP[c])
        chars += sum(len(texts[level]) for level in billed)
        closed = [c for c in conditions if c in (Condition.adaptive, Condition.redraw)]
        for c in closed:
            extra = int(c is Condition.adaptive and adaptive_start is Level.text)  # level 0 comes on top
            if c is Condition.adaptive:  # its level 1 reading is the open-loop condition's, if that is run
                chars += (max_attempts - 1 + extra * (Level.text not in billed)) * len(longest)
            else:  # its first draw is the open-loop condition's audio, if that condition is run
                draws = max_attempts - (redraw_level in billed)
                chars += draws * len(texts[redraw_level])
            seconds += (max_attempts + extra) * len(longest) / 10
            clips += max_attempts + extra
    return {"chars": chars, "stt_calls": clips, "stt_seconds": seconds}


def vendor_ref(text: str) -> VendorRef:
    """`provider[:model[:voice]]`; the model defaults to the provider's first.

    A model's name may hold a colon ("sarvam:bulbul:v3"), so the provider's own list decides where it ends.
    """
    from natspeak.providers.registry import get_provider

    provider, _, rest = text.partition(":")
    if not provider:
        raise ValueError(f"a vendor is provider[:model[:voice]], not {text!r}")
    models = get_provider(provider).models
    if not rest or rest.startswith(":"):
        model, voice = models[0], rest[1:]
    else:
        model = next(
            (m for m in sorted(models, key=len, reverse=True) if rest == m or rest.startswith(f"{m}:")), None
        )
        if model is None:
            raise ValueError(f"{provider} has no model {rest!r}; it has {', '.join(models)}")
        voice = rest[len(model) + 1 :]
    return VendorRef(provider=provider, model=model, voice=voice or "default")
