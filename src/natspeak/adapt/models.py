"""Data shapes shared by the adaptive layer's four parts. Design: docs/adapt-design.md.

Conventions follow contracts/models.py: times in seconds unless the name says ms, character offsets are
half-open code point indices, money is INR. Offsets in a `Plan` point into `Plan.text` (the text sent to
be spoken), not into `Utterance.text`; `span_index` links the two.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from natspeak.contracts import CheckResult, Language, SpanKind, SynthStatus, Verdict

if TYPE_CHECKING:
    from natspeak.stt.base import Transcript


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Channel(StrEnum):
    wideband = "wideband"
    phone = "phone"
    phone_noisy = "phone_noisy"


class Level(IntEnum):
    default = 0  # the vendor's own reading
    text = 1  # text shaping only
    native = 2  # vendor parameters, per request or per stitched span
    warp = 3  # post-processing


class Condition(StrEnum):
    level0 = "level0"
    level1 = "level1"
    level2 = "level2"
    level3 = "level3"
    redraw = "redraw"  # the best open-loop plan, redrawn through the adaptive loop's selector
    adaptive = "adaptive"


class Lever(StrEnum):
    spoken_forms = "spoken_forms"
    grouping = "grouping"
    punctuation = "punctuation"
    say_twice = "say_twice"
    rephrase = "rephrase"  # another spoken form of a value the recogniser missed
    pace_request = "pace_request"
    pause_markup = "pause_markup"
    stitch_span = "stitch_span"
    warp_rate = "warp_rate"
    warp_pause = "warp_pause"
    warp_emphasis = "warp_emphasis"


class Need(StrEnum):
    """A control the layer wants from a vendor. Keys both the capability table and friction events."""

    request_pace = "request_pace"
    span_pace = "span_pace"
    exact_pause = "exact_pause"
    punctuation_pause = "punctuation_pause"
    span_emphasis = "span_emphasis"
    continuity = "continuity"  # context for a stitched span
    word_timings = "word_timings"
    pronunciation = "pronunciation"
    seed = "seed"
    clean_ending = "clean_ending"  # a clip that does not stop in the middle of a sound


VENDOR_TIMINGS = ("synthetic", "elevenlabs")  # providers whose answers carry word or character times
Evidence = Literal["measured", "cited", "assumed"]
RateUnit = Literal["digits_s", "syllables_s"]
TEXT_LEVERS = frozenset(
    {Lever.spoken_forms, Lever.grouping, Lever.punctuation, Lever.say_twice, Lever.rephrase}
)
Style = Literal["v1", "v2", "v3"]  # how level 1 words and groups a value: `text.style_v2`, `text.style_v3`
OnMiss = Literal["rephrase", "slow"]  # what a recogniser miss leads to (design section 5)


def group_sizes(n: int) -> list[int]:
    """Group sizes for `n` digits or characters: 10 is 3-3-4, 4 is 2-2, else 3s, the last 2 to 4."""
    if n <= 0:
        raise ValueError("there is nothing to group")
    if n == 4:
        return [2, 2]
    sizes = []
    while n > 4:
        sizes.append(3)
        n -= 3
    return [*sizes, n]


def span_rate(units: int, start_s: float, end_s: float, inner_pauses_s: tuple[float, ...] = ()) -> float:
    """Units per second of speaking time: every silence inside the span is taken out of its duration.

    The one definition of a span's rate, for the policy's targets, the realiser and the checks.
    """
    speaking = end_s - start_s - sum(inner_pauses_s)
    if units <= 0 or speaking <= 0:
        raise ValueError("a rate needs units and some speaking time")
    return units / speaking


def ceiling_chars(source_chars: int, shaped_chars: int, max_attempts: int, redraw: bool = True) -> int:
    """Most characters one channel of a benchmark run can bill: level 0, adaptive retries, redraws.

    Level 0 is shared: it is adaptive's attempt 0. The redraw control then draws the open-loop plan up to
    `max_attempts` times (its first draw is the open-loop condition itself). Repeats and stitching add a
    little.
    """
    draws = (max_attempts - 1) + (max_attempts if redraw else 0)
    return source_chars + draws * shaped_chars


class ListenerContext(_Model):
    channel: Channel = Channel.phone
    repeat_requests: int = Field(default=0, ge=0)
    slow_pace: bool = False
    max_length_ratio: float = Field(default=1.6, ge=1.0)  # result duration / plain (level 0) duration
    max_length_ratio_repeat: float = Field(default=3.0, ge=1.0)  # the cap after 2 or more repeat requests

    @property
    def length_cap(self) -> float:
        if self.repeat_requests >= 2:
            return max(self.max_length_ratio, self.max_length_ratio_repeat)
        return self.max_length_ratio


class Budget(_Model):
    """Per utterance. The first attempt (level 0) is always made."""

    max_attempts: int = Field(default=5, ge=1)
    max_cost_inr: float = Field(default=2.0, ge=0)
    max_latency_s: float | None = Field(default=None, gt=0)


class SpanTarget(_Model):
    kind: SpanKind
    language: Language
    rate_unit: RateUnit
    max_rate: float = Field(gt=0)  # an upper bound: slower passes
    pause_before_ms: int = Field(default=0, ge=0)
    pause_after_ms: int = Field(default=0, ge=0)
    group_pause_ms: int = Field(default=0, ge=0)
    grouping: list[int] = Field(default_factory=list)  # digits or characters per group; empty = none
    emphasis: bool = False
    evidence: Evidence = "assumed"
    source: str = ""
    pause_gates: bool = True  # False: a measured target's missed pauses are reported, only its rate gates

    @property
    def gates(self) -> bool:
        """Whether a missed rate or pause target may fail an attempt: only once the number is measured."""
        return self.evidence == "measured"

    @model_validator(mode="after")
    def _groups_positive(self):
        if any(n <= 0 for n in self.grouping):
            raise ValueError("group sizes must be positive")
        return self


class ShapedSpan(_Model):
    """One critical span as it appears in the text to be spoken."""

    span_index: int = Field(ge=0)  # index into Utterance.spans
    occurrence: int = Field(default=0, ge=0, le=1)  # 1 is the repeated reading
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    groups: list[tuple[int, int]] = Field(default_factory=list)  # (start, end) in Plan.text, inside the span
    units: int = Field(default=0, ge=0)  # digits or syllables, counted as target.rate_unit says
    target: SpanTarget
    handled: bool = True  # False: no spoken form or no target; the source text was passed through
    form: int = Field(default=0, ge=0)  # which of `text.spoken.variants` is used; 0 is the first choice

    @model_validator(mode="after")
    def _ordered(self):
        if self.char_end <= self.char_start:
            raise ValueError("a shaped span must cover at least one character")
        last = self.char_start
        for a, b in self.groups:
            if a < last or b <= a or b > self.char_end:
                raise ValueError(f"group ({a}, {b}) is empty, out of order or outside the span")
            last = b
        if self.handled and not self.units:
            raise ValueError("a handled span needs its units: a rate over nothing always passes")
        grouping = self.target.grouping
        if grouping and self.target.rate_unit == "digits_s" and sum(grouping) != self.units:
            raise ValueError(f"grouping {grouping} does not add up to {self.units} units")
        return self


class LeverUse(_Model):
    lever: Lever
    span_index: int | None = None  # None: the whole request
    param: str | None = None  # the vendor's parameter or tag, when one is used
    value: float | str | None = None


class Plan(_Model):
    level: Level
    text: str = Field(min_length=1)
    spans: list[ShapedSpan] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)  # for the whole-text synthesis request
    levers: list[LeverUse] = Field(default_factory=list)
    say_twice: bool = False  # one span is said again; its second reading is occurrence 1
    predicted_duration_s: float | None = Field(default=None, gt=0)  # set by the policy, for the length cap
    style: Style = "v1"  # what a stored plan without the field is; the policy always sets it

    @model_serializer(mode="wrap")
    def _v1_as_before(self, handler):
        """A v1 plan is written without `style`: its JSON, and file names made from it, stay as they were."""
        out = handler(self)
        if out.get("style") == "v1":
            del out["style"]
        return out

    @model_validator(mode="after")
    def _consistent(self):
        if len({(s.span_index, s.occurrence) for s in self.spans}) != len(self.spans):
            raise ValueError("the same span is listed twice")
        repeats = sum(s.occurrence for s in self.spans)
        if self.say_twice and repeats != 1:
            raise ValueError("say_twice repeats exactly one span")
        if self.level is Level.default and any(s.groups for s in self.spans):
            raise ValueError("level 0 is the source text: it has no groups")
        if self.level is Level.text and (self.params or any(u.lever not in TEXT_LEVERS for u in self.levers)):
            raise ValueError("level 1 is text shaping only")
        if any(s.char_end > len(self.text) for s in self.spans):
            raise ValueError("a span runs past the text")
        if self.level is Level.default and (self.params or self.levers or self.say_twice):
            raise ValueError("level 0 is the vendor's default reading: no params, levers or repeat")
        if not self.say_twice and any(s.occurrence for s in self.spans):
            raise ValueError("a second occurrence needs say_twice")
        return self


class CheckTier(IntEnum):
    signal = 0  # needs only the audio
    timing = 1  # needs word or syllable times
    recogniser = 2  # channel simulator and speech-to-text


class Check(CheckResult):
    tier: CheckTier
    span_index: int | None = None
    gate: bool = True  # a failed gate escalates; a failed non-gate is only reported


class SpanScore(_Model):
    span_index: int = Field(ge=0)
    kind: SpanKind
    correct: bool | None = None  # None: not put to a recogniser, or the kind cannot be matched
    rate: float | None = Field(default=None, ge=0)
    rate_unit: RateUnit | None = None
    pause_before_ms: float | None = Field(default=None, ge=0)
    pause_after_ms: float | None = Field(default=None, ge=0)
    min_group_pause_ms: float | None = Field(default=None, ge=0)


class Scorecard(_Model):
    checks: list[Check] = Field(default_factory=list)
    spans: list[SpanScore] = Field(default_factory=list)
    duration_s: float = Field(ge=0)
    length_ratio: float = Field(gt=0)
    recogniser: str | None = None  # None: the round trip was not run
    transcript: str | None = None
    simulated: bool = False  # True when the recogniser is the mock: tests logic, not intelligibility
    stt_cost_inr: float = Field(default=0.0, ge=0)
    stt_latency_ms: float = Field(default=0.0, ge=0)

    @property
    def passed(self) -> bool:
        return (
            self.recogniser is not None
            and all(c.passed for c in self.checks if c.gate)
            and not any(s.correct is False for s in self.spans)
        )


class Attempt(_Model):
    index: int = Field(ge=0)
    plan: Plan
    status: SynthStatus = SynthStatus.ok
    audio_path: Path | None = None
    duration_s: float | None = Field(default=None, ge=0)
    request_hashes: list[str] = Field(default_factory=list)  # more than one when stitched
    cost_inr: float = Field(default=0.0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0)
    cpu_s: float = Field(default=0.0, ge=0)
    scorecard: Scorecard | None = None
    error: str | None = None
    joins_s: list[float] = Field(default_factory=list)  # stitch points, for the click check
    repeat_start_s: float | None = Field(default=None, ge=0)  # where the second reading (and lead-in) begins
    draw: int = Field(default=0, ge=0)  # n > 0: a fresh vendor take of a plan already drawn

    @property
    def total_cost_inr(self) -> float:
        """Synthesis plus the loop's speech-to-text: what max_cost_inr is compared with."""
        return self.cost_inr + (self.scorecard.stt_cost_inr if self.scorecard else 0.0)

    @model_validator(mode="after")
    def _consistent(self):
        if self.status is not SynthStatus.ok and self.audio_path is not None:
            raise ValueError("a failed attempt has no audio")
        if self.plan.say_twice and self.audio_path is not None and self.repeat_start_s is None:
            raise ValueError("say_twice audio must say where the repeat starts")
        if self.scorecard:
            ungated = {s.span_index for s in self.plan.spans if not s.target.gates}
            for c in self.scorecard.checks:
                if c.tier is CheckTier.timing and c.gate and c.span_index in ungated:
                    raise ValueError(f"check {c.name!r} gates on a target that has not been measured")
        return self


class FrictionReason(StrEnum):
    missing = "missing"  # the API has no such control
    ignored = "ignored"  # it has one and the probe saw no effect
    rejected = "rejected"  # it has one and the request was refused
    untested = "untested"  # documented but not shown to work


class FrictionEvent(_Model):
    provider: str
    model: str
    voice: str = "default"
    need: Need
    reason: FrictionReason
    offered: str  # what the API does offer, in words
    workaround: str
    cost_inr: float = Field(default=0.0, ge=0)  # extra, caused by the workaround
    latency_ms: float = Field(default=0.0, ge=0)
    cpu_s: float = Field(default=0.0, ge=0)
    audible_risk: str = ""
    utterance_id: str
    attempt_index: int = Field(ge=0)
    language: Language
    span_kind: SpanKind | None = None


class StopReason(StrEnum):
    passed = "passed"
    max_attempts = "max_attempts"
    max_cost = "max_cost"
    max_latency = "max_latency"
    no_more_levers = "no_more_levers"
    no_more_alternatives = "no_more_alternatives"  # every other way to say the missed value has been tried
    failed = "failed"  # no attempt produced audio


class Trace(_Model):
    utterance_id: str
    provider: str
    model: str
    voice: str = "default"
    context: ListenerContext
    attempts: list[Attempt] = Field(default_factory=list)
    chosen: int | None = None  # index into attempts
    stop_reason: StopReason
    on_readback_miss: OnMiss | None = None  # set by the loop; None for an open-loop trace
    friction: list[FrictionEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self):
        if [a.index for a in self.attempts] != list(range(len(self.attempts))):
            raise ValueError("attempt indexes must run 0, 1, 2, ...")
        if self.chosen is None:
            if self.stop_reason is not StopReason.failed:
                raise ValueError("only a failed run may choose no attempt")
        elif self.stop_reason is StopReason.failed:
            raise ValueError("a failed run chooses no attempt")
        elif not 0 <= self.chosen < len(self.attempts) or self.attempts[self.chosen].audio_path is None:
            raise ValueError("chosen must point at an attempt with audio")
        return self


class AdaptResult(_Model):
    audio_path: Path | None
    sample_rate: int | None = None
    scorecard: Scorecard | None
    trace: Trace


class CapabilityRow(_Model):
    """One control of one vendor model (and voice), filled from documentation and then the live probe."""

    provider: str
    model: str
    voice: str = "default"
    need: Need
    native: str | None = None  # parameter or markup name; None: the API offers nothing
    verdict: Verdict = Verdict.untested
    lo: float | None = None
    hi: float | None = None
    evidence: str = ""
    probed_on: str | None = None  # YYYY-MM-DD
    languages: list[Language] = Field(default_factory=list)  # languages the probe's verdict was measured on

    @model_validator(mode="after")
    def _consistent(self):
        if self.native is None and self.verdict is not Verdict.untested:
            raise ValueError("a verdict needs a native control to be about")
        if self.lo is not None and self.hi is not None and self.hi < self.lo:
            raise ValueError("hi is below lo")
        return self

    @property
    def usable(self) -> bool:
        return self.native is not None and self.verdict is Verdict.works

    def usable_for(self, language: Language) -> bool:
        """What the policy asks: a verdict measured on other languages is not carried over."""
        return self.usable and language in self.languages


def span_slowing_lever(
    request_pace: CapabilityRow, span_pace: CapabilityRow, language: Language
) -> Lever:
    """How to slow one span. Stitching slows its piece through request pace, so without that only warp can."""
    if span_pace.usable_for(language):
        return Lever.pace_request  # the vendor's own span-level rate, with `span_index` set
    if request_pace.usable_for(language):
        return Lever.stitch_span
    return Lever.warp_rate


class VendorRef(_Model):
    provider: str
    model: str
    voice: str = "default"


class BenchRow(_Model):
    """One row per critical span x condition x channel x vendor."""

    run_id: str
    utterance_id: str
    language: Language
    scenario: str | None = None
    provider: str
    model: str
    voice: str = "default"
    channel: Channel
    condition: Condition
    span_index: int = Field(ge=0)
    kind: SpanKind
    handled: bool
    # First reading only (audio before repeat_start_s). None only with an error or handled=False.
    correct: bool | None
    correct_full: bool | None = None  # the whole audio, repeat included
    split: Literal["dev", "test"] = "test"
    transcript: str | None = None
    heard: str | None = None  # Match.heard: the stretch of the transcript that was compared
    match_score: float | None = Field(default=None, ge=0, le=1)
    draws: int = Field(default=1, ge=0)  # vendor takes the selector could choose from
    recogniser: str | None = None
    simulated: bool = False
    duration_s: float | None = Field(default=None, ge=0)
    baseline_duration_s: float | None = Field(default=None, ge=0)
    cost_inr: float = Field(default=0.0, ge=0)  # whole utterance, repeated on each of its rows
    latency_ms: float = Field(default=0.0, ge=0)  # likewise
    attempts: int = Field(default=1, ge=0)
    say_twice: bool = False
    error: str | None = None

    @model_validator(mode="after")
    def _scored_by_someone(self):
        if self.correct is not None and (self.recogniser is None or self.error):
            raise ValueError("a scored row needs a recogniser and no error")
        if self.correct is None and self.handled and not self.error:
            raise ValueError("an unscored row needs an error: every span stays in the denominator")
        return self

    @property
    def counted_correct(self) -> bool:
        """The metric's numerator. The denominator is every row, so errors count as wrong."""
        return self.correct is True


@runtime_checkable
class Recogniser(Protocol):
    """What the loop and the benchmark need from speech-to-text. Adapters wrap natspeak.stt."""

    name: str
    simulated: bool

    def transcribe(self, audio_path: Path, language: Language) -> Transcript:
        """A natspeak.stt Transcript, so its cost and latency reach the budget and the report."""
        ...
