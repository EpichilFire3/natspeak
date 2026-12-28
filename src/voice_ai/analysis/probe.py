"""Provider probe: send the same texts with one parameter changed at a time, measure, and judge.

How a verdict is reached, per provider, model and parameter
- Each swept clip is compared with the same text at default settings, or with the same text at the
  neutral value when the plan says `against: control`. A step's change is the median over the texts.
- Each change has a margin: the 95% uncertainty of that median, from the spread over the texts or
  from the repeated default runs, whichever is larger. A change counts when it is beyond both the
  margin and the minimum in JUDGED_ON.
- Clips that were cut off are left out. A step needs at least half of its texts, and at least 3 when
  the plan has that many.
- works: a step moves the expected way, none moves the wrong way, and the control does not move. The
  evidence starts with "Partly" and names the steps that did not move or had too few texts.
- ignored: every step was measured, few texts were refused, and even half of the requested
  effect is ruled out.
- rejected: the vendor answered 4xx at every value other than the neutral one, for texts that it
  accepted without the parameter.
- untested: everything else, including no key, no cached clip, too much noise, missing clips and a
  change in the wrong direction. The evidence says which.

Repeat runs
Identical requests have identical cache keys, so a repeat would replay the first clip. Run k > 0
therefore uses its own cache folder, `<cache_dir>/_repeats/<k>`. The request the vendor sees is
unchanged, and one cost guard (with one ledger) covers all the folders.

The live study (`collect`, `capability_rows`) judges less strictly than `judge`: see `pace_verdict`. It
keeps clips that stop in mid-sound, records the flag in probe.csv and names it in the pace evidence.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contracts import Capability, ProbeRow, SynthRequest, SynthResult, SynthStatus, TestItem, Verdict
from .measures import F0_STEP_S, f0_track, find_pauses, measure_clip

if TYPE_CHECKING:
    from ..cache.store import CacheStore
    from ..cost.guard import CostGuard

REPEAT_PARAM = "_repeat"  # marks repeated default runs in probe.csv; never sent to a vendor
# These say something about the account, not about the parameter.
ACCOUNT_CODES = frozenset({401, 402, 403, 407, 408, 429})
STOP_CODES = frozenset({401, 402, 403, 429})  # bad key, no credit, rate limit: later calls would fail too

UNITS = {
    "duration_s": "s", "speech_s": "s", "phonated_s": "s", "pause_count": "", "pause_total_s": "s",
    "pause_max_s": "s", "f0_median_hz": "Hz", "f0_range_st": "st", "voiced_fraction": "",
    "final_slope_st_s": "st/s", "final_rise_st": "st", "level_dbfs": "dBFS", "rate_syl_s": "syl/s",
    "cut_off": "",
}

Expect = Literal["pitch", "rate", "level", "pause"]
# What each expectation is judged on: measure, unit of the change, smallest believable change.
JUDGED_ON: dict[str, tuple[str, str, float]] = {
    "pitch": ("f0_median_hz", "st", 0.3),
    "rate": ("rate_syl_s", "%", 3.0),
    "level": ("level_dbfs", "dB", 0.5),
    "pause": ("pause_total_s", "s", 0.05),
}
MIN_TEXTS = 3  # per step, when the plan has that many
REFUSED_SHARE = 0.2  # with this share of a step's texts refused, no change is not `ignored`
SHARED_LIMIT_TEXTS = 3  # this many texts with one and the same longest duration is a length limit


# --- plan -------------------------------------------------------------------------------------------


class _Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")


Items = Literal["all", "sweep"] | int


class Defaults(_Plan):
    items: Items = "all"


class Repeats(_Plan):
    runs: int = Field(default=3, ge=1)
    items: Items = "sweep"


class Sweep(_Plan):
    param: str
    values: list[float] = Field(min_length=1)
    expect: Expect
    neutral: float
    items: Items = "sweep"
    requested: Literal["semitones", "ratio", "ms"] | None = None
    # The smallest effect worth finding, in the judged unit, when the parameter's scale is undocumented.
    min_effect: float | None = Field(default=None, gt=0)
    against: Literal["default", "control"] = "default"

    @model_validator(mode="after")
    def _has_control(self):
        if self.against == "control" and self.neutral not in self.values:
            raise ValueError(f"{self.param}: `against: control` needs the neutral value in `values`")
        return self

    def requested_change(self, value: float) -> float | None:
        """The change the value asks for, in the unit the verdict uses."""
        if self.requested == "semitones":
            return value - self.neutral
        if self.requested == "ratio":
            return 100 * (value / self.neutral - 1)
        if self.requested == "ms":
            return (value - self.neutral) / 1000
        return None

    def effect(self, value: float) -> float:
        """The size of effect the run has to be able to see before it may say `ignored`."""
        asked = self.requested_change(value)
        return abs(asked) if asked else self.min_effect or 3 * JUDGED_ON[self.expect][2]


class Target(_Plan):
    provider: str
    model: str
    voice: str = "default"
    defaults: Defaults = Field(default_factory=Defaults)
    repeats: Repeats = Field(default_factory=Repeats)
    sweeps: list[Sweep] = Field(default_factory=list)


class StudyVendor(_Plan):
    """One vendor model in the live study: which controls to send, and how many sentences of each section."""

    provider: str
    model: str
    voice: str = "default"
    pace_param: str | None = "speed"
    pace_values: list[float | str] = Field(default_factory=list)
    pace_sentences: int = 0  # per language, of the plain sentences and again of the digit ones
    punct_sentences: dict[str, int] = Field(default_factory=dict)  # per language
    extra_variants: dict[str, str] = Field(default_factory=dict)  # more joiners, e.g. a vendor's pause tag
    value_sentences: int = 0  # values of each kind, per language
    repeat_sentences: int = 0  # pace sentences sent again, to see the spread between identical requests
    repeat_takes: int = 0
    seed_sentences: int = 0
    seed_params: dict[str, Any] = Field(default_factory=dict)
    level_sweeps: dict[str, list[float]] = Field(default_factory=dict)  # pitch, loudness
    context: bool = False  # previous_text and next_text around a stitched span


class Study(_Plan):
    """The live vendor study (data/probe/): written texts for pace, pauses, values and stitching."""

    plain: dict[str, list[str]]
    digit: dict[str, list[str]]
    punct: dict[str, list[tuple[str, str]]]  # (before, after) the one boundary that is varied
    stops: dict[str, str]  # the sentence-ending mark of each language
    carriers: dict[str, dict[str, str]]  # language -> value kind -> text with {v}
    values: dict[str, list[str]]  # value kind -> written forms
    join: dict[str, tuple[str, str, str]]  # language -> (before, span, after)
    vendors: list[StudyVendor]


class ProbePlan(_Plan):
    version: Literal[1] = 1
    variant: Literal["punctuated", "unpunctuated"] = "punctuated"
    targets: list[Target]
    offline_targets: list[Target] = Field(default_factory=list)
    study: Study | None = None

    def restricted_to(self, name: str, models: Sequence[str] = ()) -> ProbePlan:
        """The plan for one provider: its own targets, or else its default settings only."""
        found = [t for t in [*self.offline_targets, *self.targets] if t.provider == name]
        if not found:
            found = [Target(provider=name, model=models[0] if models else "default")]
        return self.model_copy(update={"targets": found, "offline_targets": []})


@dataclass(frozen=True)
class ProbeCall:
    request: SynthRequest
    item: TestItem
    param: str | None = None  # None for default settings
    value: float | None = None
    repeat: int = 0  # > 0 for a repeated default run


def load_plan(path: str | Path) -> ProbePlan:
    return ProbePlan.model_validate(yaml.safe_load(Path(path).read_text("utf-8")))


def _select(items: Sequence[TestItem], which: Items) -> list[TestItem]:
    if which == "all":
        return list(items)
    subset = [i for i in items if i.in_sweep_subset]
    return subset if which == "sweep" else subset[:which]


def expand_plan(plan: ProbePlan, items: Sequence[TestItem]) -> list[ProbeCall]:
    """Every request of the plan's `targets`, in order: defaults, repeats, then sweeps."""
    calls = []
    for target in plan.targets:
        def call(item: TestItem, param=None, value=None, repeat=0, target=target) -> ProbeCall:
            request = SynthRequest(
                provider=target.provider, model=target.model, voice=target.voice,
                text=getattr(item, plan.variant), language=item.language,
                params={} if param is None else {param: int(value) if float(value).is_integer() else value},
            )
            return ProbeCall(request, item, param, value, repeat)

        repeated = _select(items, target.repeats.items)
        swept = [(s, _select(items, s.items)) for s in target.sweeps]
        # Every repeated or swept text needs a default clip to compare with.
        needed = {i.id for i in _select(items, target.defaults.items)}
        needed |= {i.id for i in repeated} | {i.id for _, chosen in swept for i in chosen}
        calls += [call(i) for i in items if i.id in needed]
        calls += [call(i, repeat=k) for k in range(1, target.repeats.runs) for i in repeated]
        calls += [call(i, s.param, v) for s, chosen in swept for v in s.values for i in chosen]
    return calls


# --- verdicts ---------------------------------------------------------------------------------------


@dataclass
class Outcome:
    """What came back for one call."""

    call: ProbeCall
    result: SynthResult | None
    measures: dict[str, float] = field(default_factory=dict)
    problem: str = ""  # why there is no clip
    cut: str = ""  # why the clip looks truncated

    @property
    def ok(self) -> bool:
        return bool(self.measures)

    @property
    def usable(self) -> bool:
        return self.ok and not self.cut

    @property
    def refused(self) -> bool:
        """The vendor refused this particular request."""
        r = self.result
        return r is not None and r.status is SynthStatus.rejected and r.error_code not in ACCOUNT_CODES


def _finite(values: Iterable[float]) -> list[float]:
    return [v for v in values if math.isfinite(v)]


def change(expect: Expect, value: float, baseline: float) -> float:
    """Change from baseline in the unit the verdict uses: semitones, percent, dB or seconds."""
    if expect == "pitch":
        return 12 * math.log2(value / baseline) if value > 0 and baseline > 0 else math.nan
    if expect == "rate":
        return 100 * (value / baseline - 1) if baseline > 0 else math.nan
    return value - baseline


def _baselines(defaults: Iterable[Outcome], measure: str) -> dict[str, list[float]]:
    runs: dict[str, list[float]] = defaultdict(list)
    for o in defaults:
        if o.usable and math.isfinite(o.measures[measure]):
            runs[o.call.item.id].append(o.measures[measure])
    return runs


def mark_cut_off(outcomes: Sequence[Outcome]) -> bool:
    """Fill `cut` for truncated clips, whose rate, pauses and duration mean nothing.

    Returns True when most default clips stop in mid-sound: that is how this vendor ends its clips, so
    the sign is not used.
    """
    endings = [bool(o.measures.get("cut_off")) for o in outcomes if o.ok and o.call.param is None]
    usual = sum(endings) > len(endings) / 2
    # A length limit shows as several texts with one longest duration, at one setting or over all of them.
    groups: dict[Any, list[Outcome]] = defaultdict(list)
    for o in outcomes:
        if o.ok:
            groups[None].append(o)
            groups[o.call.param, o.call.value].append(o)
    limits: dict[Any, float] = {}
    for key, group in groups.items():
        longest = max(round(o.measures["duration_s"], 3) for o in group)
        texts = {o.call.item.id for o in group if round(o.measures["duration_s"], 3) == longest}
        if len(texts) >= SHARED_LIMIT_TEXTS:
            limits[key] = longest
    for o in outcomes:
        if not o.ok:
            continue
        duration = o.measures["duration_s"]
        timing = o.result.provider_timing if o.result else None
        last = timing.words[-1] if timing and timing.words else None
        if o.measures.get("cut_off") and not usual:
            o.cut = "the clip stops in mid-sound"
        elif round(duration, 3) in (limits.get(None), limits.get((o.call.param, o.call.value))):
            o.cut = f"several texts stop at the same {duration:.3g} s"
        elif last and last.end > duration + 0.05:
            o.cut = "the vendor's timing runs past the end of the clip"
        elif last and any(ch.isalnum() for ch in o.call.request.text[last.char_end:]):
            o.cut = "the vendor's timing stops before the end of the text"
        elif last and last.interpolated:
            o.cut = "the vendor's timing does not cover the last word"
    return usual


def noise_sd(expect: Expect, runs: dict[str, list[float]]) -> float | None:
    """Standard deviation between identical requests, or None with fewer than 2 repeated pairs.

    Estimated from the median difference within pairs, so that one octave error does not set it.

    `runs` maps an item to the values from its repeated default runs.
    """
    gaps, dof = [], 0
    for values in runs.values():
        if len(values) > 1:
            changes = np.array([change(expect, v, float(np.mean(values))) for v in values])
            gaps += [abs(float(a - b)) for a, b in combinations(changes, 2)]
            dof += len(values) - 1
    return float(np.median(gaps)) / (0.6745 * math.sqrt(2)) if dof >= 2 else None


def median_margin(changes: Sequence[float], noise: float) -> float:
    """95% uncertainty of the median of `changes`. `noise` is the sd between identical requests."""
    n = len(changes)
    if not n:
        return math.nan
    per_root = 1.253 / math.sqrt(n)  # standard error of a median, relative to the sd
    margin = 1.96 * per_root * math.sqrt(2) * noise  # sqrt(2): both clips of a pair vary
    if n >= 6:
        # The 95% interval between two order statistics: it holds whatever the outliers are.
        from scipy.stats import binom

        x, k = np.sort(changes), int(binom.ppf(0.025, n, 0.5))
        k = k if binom.cdf(k - 1, n, 0.5) <= 0.025 else k - 1
        middle = float(np.median(x))
        margin = max(margin, middle - float(x[k - 1]), float(x[n - k]) - middle)
    elif n >= 3:
        from scipy.stats import t

        margin = max(margin, float(t.ppf(0.975, n - 1)) * per_root * float(np.std(changes, ddof=1)))
    return margin


@dataclass
class Step:
    value: float
    planned: int
    changes: list[float]  # one per usable text, in the judged unit
    refused: list[Outcome]  # refusals of texts that were accepted without the parameter
    other: Counter[str]  # why the remaining texts have no change
    margin: float = math.nan
    minimum: float = 0.0

    @property
    def needed(self) -> int:
        return max(math.ceil(self.planned / 2), min(MIN_TEXTS, self.planned), 1)

    @property
    def enough(self) -> bool:
        return len(self.changes) >= self.needed

    @property
    def rejected(self) -> bool:
        return len(self.refused) >= self.needed and not self.changes

    @property
    def median(self) -> float:
        return float(np.median(self.changes)) if self.changes else math.nan

    @property
    def floor(self) -> float:
        return max(self.minimum, self.margin) if self.changes else self.minimum


@dataclass
class Judgement:
    """A verdict with the numbers behind it; the charts use these."""

    provider: str
    model: str
    sweep: Sweep
    verdict: Verdict
    evidence: str
    floor: float  # the largest step's: a change within it does not count
    steps: list[Step]

    @property
    def capability(self) -> Capability:
        return Capability(provider=self.provider, model=self.model, param=self.sweep.param,
                          verdict=self.verdict, evidence=self.evidence)


def _reason(outcomes: Iterable[Outcome]) -> str:
    """The most common reason that clips are missing, shortened."""
    counts = Counter(o.problem or o.cut for o in outcomes if o.problem or o.cut)
    if not counts:
        return "no clips"
    text = " ".join(counts.most_common(1)[0][0].split())
    return text if len(text) <= 160 else text[:157] + "..."


def _steps(sweep: Sweep, outcomes: Sequence[Outcome], runs: dict[str, list[float]], measure: str,
           sign: float, noise: float) -> list[Step]:
    accepted = {o.call.item.id for o in outcomes if o.call.param is None and o.ok}
    default = {i: float(np.median(v)) for i, v in runs.items()}
    control = {
        o.call.item.id: o.measures[measure] for o in outcomes
        if o.call.param == sweep.param and o.call.value == sweep.neutral and o.usable
        and math.isfinite(o.measures[measure])
    }
    steps = []
    for value in sweep.values:
        mine = [o for o in outcomes if o.call.param == sweep.param and o.call.value == value]
        base = control if sweep.against == "control" and value != sweep.neutral else default
        step = Step(value, len(mine), [], [], Counter(), minimum=JUDGED_ON[sweep.expect][2])
        for o in mine:
            i = o.call.item.id
            if o.refused and i in accepted:
                step.refused.append(o)
            elif o.refused:
                step.other["refused, but no accepted default to compare"] += 1
            elif not o.ok:
                step.other["no clip"] += 1
            elif o.cut:
                step.other["cut off"] += 1
            elif i not in base:
                step.other["no clip to compare with"] += 1
            elif not math.isfinite(d := sign * change(sweep.expect, o.measures[measure], base[i])):
                step.other["not measurable"] += 1
            else:
                step.changes.append(d)
        step.margin = median_margin(step.changes, noise)
        steps.append(step)
    return steps


def judge(target: Target, sweep: Sweep, outcomes: Sequence[Outcome]) -> Judgement:
    """Judge one parameter. `outcomes` are all of the target's outcomes."""
    measure, unit, _ = JUDGED_ON[sweep.expect]
    usual_ending = mark_cut_off(outcomes)
    defaults = [o for o in outcomes if o.call.param is None]
    runs = _baselines(defaults, measure)
    note, sign = "", 1.0
    if sweep.expect == "rate" and not runs and any(o.usable for o in defaults):
        measure, sign = "duration_s", -1.0  # no syllable counts: a faster clip is a shorter one
        runs = _baselines(defaults, measure)
        note = " Judged on duration, as syllables were not counted."
    if sweep.expect == "rate" and any(
        o.usable and o.call.param in (None, sweep.param) and not (o.result and o.result.provider_timing)
        for o in outcomes
    ):
        note += (" Completeness was not checked: there are no vendor timings, and a clip that leaves out "
                 "words would look faster.")
    if usual_ending:
        note += " Warning: most default clips stop in mid-sound, so clips that do were kept."
    noise = noise_sd(sweep.expect, runs)
    steps = _steps(sweep, outcomes, runs, measure, sign, noise or 0.0)
    active = [s for s in steps if s.value != sweep.neutral]
    controls = [s for s in steps if s.value == sweep.neutral]
    name = sweep.param

    def values(chosen: Iterable[Step]) -> str:
        return ", ".join(f"{s.value:g}" for s in chosen)

    def split(s: Step) -> str:
        codes = sorted({str(o.result.error_code) for o in s.refused if o.result})
        return (f"{name}={s.value:g} was refused for {len(s.refused)} of {s.planned} texts "
                f"(HTTP {', '.join(codes)}) that were accepted without it")

    refusals = "; ".join(split(s) for s in steps if s.refused)

    def quote(s: Step) -> str:
        count = f"{len(s.changes)} of {s.planned} texts"
        if s.other:
            count += ", " + ", ".join(f"{n} {why}" for why, n in s.other.items())
        if not s.changes:
            return f"{name}={s.value:g}: no measurement ({count})"
        asked = sweep.requested_change(s.value)
        if s.value == sweep.neutral:
            versus_default = ", measured from default settings" if sweep.against == "control" else ""
            count = f"control{versus_default}, {count}"
        elif asked is not None:
            count = f"requested {asked:+.2f}, {count}"
        margin = "" if noise is None else f" \u00b1{s.margin:.2f}"
        return f"{name}={s.value:g}: {s.median:+.2f}{margin} {unit} ({count})"

    versus = f"{name}={sweep.neutral:g}" if sweep.against == "control" else "default settings"
    numbers = (f"Median change in {measure} from {versus}: " + "; ".join(quote(s) for s in steps)
               + f". Changes under {JUDGED_ON[sweep.expect][2]:g} {unit} do not count.{note}")

    def done(verdict: Verdict, lead: str, quoted: bool = True) -> Judgement:
        parts = [refusals + "." if refusals else "", lead, numbers if quoted else ""]
        return Judgement(target.provider, target.model, sweep, verdict, " ".join(p for p in parts if p),
                         max((s.floor for s in steps), default=0.0), steps)

    if not any(o.usable for o in defaults):
        blocked = [o for o in defaults if o.refused]
        if blocked:
            return done(Verdict.untested, "The default request was also rejected, so this says nothing "
                                          f"about {name}: {_reason(blocked)}", quoted=False)
        return done(Verdict.untested, f"No default clip to compare with: {_reason(defaults)}", quoted=False)
    if active and all(s.rejected for s in active):
        said = _reason(o for s in active for o in s.refused)
        return done(Verdict.rejected, f"Vendor said: {said}", quoted=False)
    if not any(s.changes for s in active):
        missing = [o for o in outcomes if o.call.param == name and o.call.value != sweep.neutral]
        return done(Verdict.untested, f"No clip with {name} set could be judged: {_reason(missing)}.")
    if noise is None:
        return done(Verdict.untested, "Fewer than 2 repeated pairs of default runs, so the noise is unknown.")
    if sweep.against == "default" and any(s.enough and abs(s.median) > s.floor for s in controls):
        return done(Verdict.untested, f"Inconclusive: the control value {sweep.neutral:g}, which should "
                                      "change nothing, also changed the audio.")

    judged = [s for s in active if s.enough]
    moved = {s.value: s.median * (1 if s.value > sweep.neutral else -1) for s in judged}
    wrong = [s for s in judged if moved[s.value] < -s.floor]
    right = [s for s in judged if moved[s.value] > s.floor]
    # Flat only if even half of the effect asked for is outside the uncertainty.
    flat = [s for s in judged if abs(moved[s.value]) <= s.floor
            and abs(moved[s.value]) + s.margin < sweep.effect(s.value) / 2]
    if wrong:
        return done(Verdict.untested,
                    f"Inconclusive: the change went in the unexpected direction at {values(wrong)}.")
    short = [s for s in steps if not s.enough]
    gaps = f"Too few texts could be judged at {values(short)}." if short else ""
    if right:
        rest = [s for s in judged if s not in right]
        lead = [f"No clear change at {values(rest)}." if rest else "", gaps]
        return done(Verdict.works, " ".join(["Partly:", *filter(None, lead)]) if any(lead) else "")
    if short:
        return done(Verdict.untested, f"{gaps} At least {max(s.needed for s in short)} are needed.")
    if any(len(s.refused) >= REFUSED_SHARE * s.planned for s in active):
        return done(Verdict.untested, "Mixed: many texts were refused; the others show no clear change.")
    if len(flat) == len(active):
        return done(Verdict.ignored, "")
    noisy = [s for s in judged if s not in flat]
    return done(Verdict.untested, f"Too noisy to tell at {values(noisy)}: an effect of half the size looked "
                                  "for cannot be ruled out.")


# --- running ----------------------------------------------------------------------------------------


@dataclass
class ProbeSummary:
    n_requests: int = 0
    requests: dict[str, int] = field(default_factory=dict)  # per "provider model"
    chars: dict[str, int] = field(default_factory=dict)  # per provider
    cost_inr: dict[str, float] = field(default_factory=dict)  # per provider
    dry_run: bool = False
    statuses: dict[str, int] = field(default_factory=dict)
    capabilities: list[Capability] = field(default_factory=list)
    csv_path: Path | None = None
    capabilities_path: Path | None = None
    charts: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [f"{self.n_requests} requests" + (" (dry run, nothing sent)" if self.dry_run else "")]
        lines += [f"  {name}: {n} requests" for name, n in self.requests.items()]
        lines += [f"  {name}: {n:,} characters, about INR {self.cost_inr.get(name, 0):.2f}"
                  for name, n in self.chars.items()]
        if self.statuses:
            lines.append("  results: " + ", ".join(f"{n} {s}" for s, n in self.statuses.items()))
        lines += [f"  {c.provider} {c.model} {c.param}: {c.verdict.value}. {c.evidence}"
                  for c in self.capabilities]
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def _counts(calls: Sequence[ProbeCall], provider_for: Callable[[str], Any]) -> ProbeSummary:
    """Requests, billed characters and cost, counted as the cost guard counts them."""
    from ..cost.guard import estimate_inr

    summary = ProbeSummary(n_requests=len(calls))
    requests: Counter[str] = Counter()
    chars: Counter[str] = Counter()
    unpriced: set[str] = set()
    for c in calls:
        r, provider = c.request, provider_for(c.request.provider)
        billed = getattr(provider, "billed_chars", None)
        n = billed(r) if billed else len(r.text)
        requests[f"{r.provider} {r.model}"] += 1
        chars[r.provider] += n
        try:
            cost = provider.estimate_cost(r) if provider else estimate_inr(r.provider, r.model, n)
        except (LookupError, ValueError) as e:
            if r.provider not in unpriced:
                summary.warnings.append(f"no price for {r.provider} {r.model}: {e}")
            unpriced.add(r.provider)
            continue
        summary.cost_inr[r.provider] = summary.cost_inr.get(r.provider, 0.0) + cost
    summary.requests, summary.chars = dict(requests), dict(chars)
    return summary


def count_syllables(item: TestItem) -> int | None:
    """Spoken syllables in the item, or None when it has no countable words."""
    from ..text.normalize import normalize
    from ..text.schwa import syllable_count
    from ..text.tokens import tokenize_words

    # v1 named: the probe's cached figures were made with it, and the library default is now v3.
    text = normalize(item.punctuated, item.language, style="v1").text
    return sum(syllable_count(word, item.language) for word, _, _ in tokenize_words(text)) or None


def _rows(o: Outcome, baseline: dict[str, float]) -> list[ProbeRow]:
    c, r = o.call, o.result
    common: dict[str, Any] = {
        "provider": c.request.provider, "model": c.request.model, "voice": c.request.voice,
        "item_id": c.item.id, "language": c.item.language,
        "param": REPEAT_PARAM if c.repeat else c.param, "value": c.repeat or c.value,
        "status": r.status if r and (o.ok or r.status is not SynthStatus.ok) else SynthStatus.error,
        "latency_ms": r.latency_ms if r else 0.0, "request_hash": r.request_hash if r else "",
        "error_detail": o.problem or o.cut or None,
    }
    if not o.ok:
        return [ProbeRow(measure="none", **common)]

    def clean(v: float | None) -> float | None:
        return None if v is None or not math.isfinite(v) else v

    return [ProbeRow(measure=m, measured=clean(v), baseline=clean(baseline.get(m)), unit=UNITS[m], **common)
            for m, v in o.measures.items()]


def _write_csv(rows: Sequence[ProbeRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ProbeRow.model_fields))
        writer.writeheader()
        writer.writerows(r.model_dump(mode="json") for r in rows)


class ProbeStopped(RuntimeError):
    """A vendor refused the account, not the request, so no further call is made."""


def _outcome(call: ProbeCall, provider: Any, store: CacheStore, guard: CostGuard | None,
             syllables: int | None) -> Outcome:
    """Synthesise and measure. Any failure becomes a problem text; the probe goes on."""
    from ..audio import read_wav
    from ..cache.store import cached_synth

    try:
        result = cached_synth(provider, call.request, store, guard=guard)
    except Exception as e:  # noqa: BLE001 - a cache miss, a cap or an adapter fault must not stop the run
        return Outcome(call, None, problem=f"{type(e).__name__}: {e}")
    if result.status is not SynthStatus.ok or result.audio_path is None:
        detail = result.error_detail or "no audio returned"
        code = f"HTTP {result.error_code}: " if result.error_code else ""
        return Outcome(call, result, problem=f"{code}{detail}")
    try:
        audio, sr = read_wav(result.audio_path)
        measures = measure_clip(audio, sr, syllables)
    except Exception as e:  # noqa: BLE001 - one unreadable file must not stop the run
        return Outcome(call, result, problem=f"could not measure the clip: {type(e).__name__}: {e}")
    if not measures["phonated_s"]:
        return Outcome(call, result, problem="the clip is silent")
    return Outcome(call, result, measures)


def run_probe(
    plan_path: str | Path,
    out_dir: str | Path,
    provider_override: str | None = None,
    dry_run: bool = False,
    *,
    items: Sequence[TestItem] | None = None,
    store: CacheStore | None = None,
    guard: CostGuard | None = None,
    charts: bool = True,
) -> ProbeSummary:
    """Run the plan and write probe.csv, capabilities.json and charts/*.png to `out_dir`.

    `provider_override` runs only that provider, using its section of the plan (`offline_targets`
    included). `guard` covers every request; pass one to raise the caps. A dry run writes nothing.
    A vendor that answers 401, 402, 403 or 429 stops the run with ProbeStopped, and no result is written.
    """
    from ..cache.store import CacheStore
    from ..cost.guard import CostGuard
    from ..providers.registry import get_provider

    plan = load_plan(plan_path)
    if items is None:
        from ..text.testset import load_testset

        items = load_testset()
    providers: dict[str, Any] = {}
    unavailable: dict[str, str] = {}

    def provider_for(name: str) -> Any:
        if name not in providers and name not in unavailable:
            try:
                providers[name] = get_provider(name)
            except Exception as e:  # noqa: BLE001 - e.g. no key or no binary; its rows become untested
                unavailable[name] = f"{type(e).__name__}: {e}"
        return providers.get(name)

    if provider_override:
        found = provider_for(provider_override)
        if found is None:
            why = unavailable[provider_override]
            raise ValueError(f"provider {provider_override!r} is unavailable: {why}")
        providers[found.name] = found
        plan = plan.restricted_to(found.name, found.models)

    calls = expand_plan(plan, items)
    summary = _counts(calls, provider_for)
    summary.dry_run = dry_run
    if dry_run:
        return summary

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = store or CacheStore()
    guard = guard or CostGuard.from_settings(store.root / "ledger.jsonl")
    syllables = {i.id: count_syllables(i) for i in items}
    stores = {0: store}
    outcomes = []
    for call in calls:
        provider = provider_for(call.request.provider)
        if provider is None:
            outcomes.append(Outcome(call, None, problem=unavailable[call.request.provider]))
            continue
        if call.repeat not in stores:
            stores[call.repeat] = CacheStore(store.root / "_repeats" / str(call.repeat), store.mode)
        done = _outcome(call, provider, stores[call.repeat], guard, syllables[call.item.id])
        if done.result and done.result.error_code in STOP_CODES:
            raise ProbeStopped(
                f"the probe stopped at request {len(outcomes) + 1} of {len(calls)}: {provider.name} answered "
                f"{done.problem}. Nothing more was sent and no result was written. The answers so far are in "
                "the cache; once this is fixed, run the same command again to go on"
            )
        outcomes.append(done)

    rows: list[ProbeRow] = []
    judgements: list[Judgement] = []
    for target in plan.targets:
        mine = [o for o in outcomes
                if (o.call.request.provider, o.call.request.model) == (target.provider, target.model)]
        mark_cut_off(mine)
        defaults = [o for o in mine if o.call.param is None]
        baselines: dict[str, dict[str, float]] = defaultdict(dict)
        for m in UNITS:
            for item_id, values in _baselines(defaults, m).items():
                baselines[item_id][m] = float(np.mean(values))
        for o in mine:
            rows += _rows(o, {} if o.call.param is None and not o.call.repeat else baselines[o.call.item.id])
        judgements += [judge(target, s, mine) for s in target.sweeps]

    summary.statuses = dict(Counter(
        "cut off" if o.cut else "ok" if o.ok else "rejected" if o.refused else "no clip" for o in outcomes))
    summary.capabilities = [j.capability for j in judgements]
    summary.csv_path = out / "probe.csv"
    _write_csv(rows, summary.csv_path)
    summary.capabilities_path = out / "capabilities.json"
    verdicts = [c.model_dump(mode="json") for c in summary.capabilities]
    text = json.dumps(verdicts, ensure_ascii=False, indent=2)
    summary.capabilities_path.write_text(text + "\n", "utf-8")
    if charts:
        from .charts import draw_charts

        summary.charts = draw_charts(rows, judgements, out / "charts")
    return summary


# --- live study: pace, punctuation pauses, value readings, stitching ----------------------------------

# What goes at the varied boundary. `{stop}` is the language's full stop or danda.
JOINERS = {
    "nothing": " ", "comma": ", ", "stop": "{stop} ", "ellipsis": "... ", "dash": " \u2014 ",
    "newline": "\n", "two_commas": ",, ",
}


@dataclass(frozen=True)
class StudyCall:
    section: str  # pace | punct | value | level | join | seed
    item: str  # the sentence's id, e.g. hi-plain0
    variant: str  # default, the parameter's value, the joiner, the value kind or the stitched piece
    request: SynthRequest
    take: int = 0  # > 0: the same request again
    boundary: str = ""  # punct: the text before the varied boundary
    value: str = ""  # value: what was written


def study_calls(study: Study, v: StudyVendor, limit: int | None = None) -> list[StudyCall]:
    """One vendor model's requests, most important first. `limit` is the pilot: the first few of them."""

    def call(section, item, variant, language, text, params=None, take=0, **extra) -> StudyCall:
        request = SynthRequest(provider=v.provider, model=v.model, voice=v.voice, text=text,
                               language=language, params=params or {})
        return StudyCall(section, item, variant, request, take, **extra)

    calls: list[StudyCall] = []
    sentences = [
        (f"{lang[:2]}-{kind}{k}", lang, text)
        for k in range(v.pace_sentences)
        for kind, table in (("plain", study.plain), ("digit", study.digit))
        for lang, texts in table.items() for text in texts[k:k + 1]
    ]
    for item, lang, text in sentences:
        calls.append(call("pace", item, "default", lang, text))
        calls += [call("pace", item, str(x), lang, text, {v.pace_param: x}) for x in v.pace_values]
    most = max(v.punct_sentences.values(), default=0)
    for k in range(most):
        for lang, pairs in study.punct.items():
            if k >= min(v.punct_sentences.get(lang, 0), len(pairs)):
                continue
            left, right = pairs[k]
            for name, joiner in {**JOINERS, **v.extra_variants}.items():
                stop = study.stops[lang]
                text = left + joiner.format(stop=stop) + right + stop
                calls.append(call("punct", f"{lang[:2]}-punct{k}", name, lang, text, boundary=left))
    for k in range(v.value_sentences):
        for kind, written in study.values.items():
            for lang, carriers in study.carriers.items():
                for value in written[k:k + 1]:
                    calls.append(call("value", f"{lang[:2]}-{kind}{k}", kind, lang,
                                      carriers[kind].format(v=value), value=value))
    repeated = sentences[: v.repeat_sentences]
    for take in range(1, v.repeat_takes + 1):
        calls += [call("pace", item, "default", lang, text, take=take) for item, lang, text in repeated]
    for item, lang, text in sentences[: v.seed_sentences]:
        calls += [call("seed", item, "seeded", lang, text, v.seed_params, take) for take in (0, 1)]
    for param, values in v.level_sweeps.items():
        for item, lang, text in [s for s in sentences if "-plain0" in s[0]]:
            calls += [call("level", item, f"{param}={x:g}", lang, text, {param: x}) for x in values]
    if v.context:
        for take in (0, 1):
            for lang, (before, span, after) in study.join.items():
                item, seed = f"{lang[:2]}-join", dict(v.seed_params)
                calls.append(call("join", item, "before", lang, before, seed, take))
                calls.append(call("join", item, "alone", lang, span, seed, take))
                context = {**seed, "previous_text": before, "next_text": after}
                calls.append(call("join", item, "context", lang, span, context, take))
    return calls if limit is None else calls[:limit]


def boundary_index(boundary: str, words: Sequence[tuple[str, float, float]]) -> int | None:
    """Index of the last timed word before the boundary, matching the text before it letter by letter.

    Punctuation, marks' encoding and the recogniser's own word splits are ignored. None when the words
    heard do not cover the boundary.
    """
    import unicodedata
    from difflib import SequenceMatcher

    def letters(text: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFD", text.lower())
                       if unicodedata.category(c)[0] in "LMN")

    wanted = letters(boundary)
    heard, owner = "", []
    for i, (text, _, _) in enumerate(words):
        heard += letters(text)
        owner += [i] * len(letters(text))
    blocks = SequenceMatcher(None, wanted, heard, autojunk=False).get_matching_blocks()
    ends = [(a + size, b + size) for a, b, size in blocks if size]
    if not ends:
        return None
    reached, at = max(((a, b) for a, b in ends), key=lambda e: e[0])
    if reached < 0.7 * len(wanted):
        return None
    index = owner[min(at + len(wanted) - reached, len(owner)) - 1]
    return index if index + 1 < len(words) else None


def boundary_pause(audio: np.ndarray, sr: int, words: Sequence[tuple[str, float, float]],
                   boundary: str) -> float | None:
    """Seconds of silence in the signal at the boundary; 0 when the words run on. None: not located.

    The word times only say where to look (from the middle of the word before to the middle of the word
    after); the silence itself is measured on the audio, down to 30 ms.
    """
    i = boundary_index(boundary, words)
    if i is None:
        return None
    lo = (words[i][1] + words[i][2]) / 2
    hi = (words[i + 1][1] + words[i + 1][2]) / 2
    inside = [min(b, hi) - max(a, lo) for a, b in find_pauses(audio, sr, min_s=0.03) if b > lo and a < hi]
    return max(inside, default=0.0)


def edge_f0(audio: np.ndarray, sr: int, end: bool, window_s: float = 0.3) -> float:
    """Median F0 in Hz over the last (`end`) or first `window_s` of voiced frames; NaN if unvoiced."""
    _, hz = f0_track(audio, sr)
    voiced = hz[hz > 0]
    n = int(round(window_s / F0_STEP_S))
    if voiced.size < 10:
        return math.nan
    return float(np.median(voiced[-n:] if end else voiced[:n]))


def f0_join_jump(before: np.ndarray, after: np.ndarray, sr: int) -> float:
    """Semitones from the end of one clip to the start of the next, as they would be heard stitched."""
    a, b = edge_f0(before, sr, end=True), edge_f0(after, sr, end=False)
    return 12 * math.log2(b / a) if a > 0 and b > 0 else math.nan


def speed_factor(default: dict[str, float], changed: dict[str, float]) -> float:
    """Achieved speed against the default take of the same text: 1.25 means a quarter faster.

    Pauses of 150 ms or more are left out of both, so this is the rate of the speaking itself.
    """
    return default["phonated_s"] / changed["phonated_s"]


def pace_verdict(factors: dict[float, list[float]], noise: float | None) -> Verdict:
    """`factors` maps each requested speed to the achieved factors, one per sentence.

    Each median has a margin (`median_margin`, from the spread over sentences and between identical
    requests). Without repeats (`noise` None), or with a step moving the wrong way, it is untested.
    works: at the outermost value of each side the median moved the right way by more than the margin (and
    at least 5%). A middle step may still do nothing: see `weak_steps`.
    ignored: no step moved beyond its margin, and at the outermost values even half of the change asked
    for is ruled out. Too much noise to rule that out is untested, not ignored.
    """
    sides = [min(factors), max(factors)]
    if noise is None or any(not factors.get(x) for x in sides):
        return Verdict.untested
    moved = {x: _moved(x, f) for x, f in factors.items() if f}
    margin = {x: median_margin([v - 1 for v in f], noise) for x, f in factors.items() if f}
    floor = {x: max(margin[x], 0.05) for x in moved}
    if any(moved[x] < -floor[x] for x in moved):
        return Verdict.untested
    if all(moved[x] > floor[x] for x in sides):
        return Verdict.works
    if all(abs(moved[x]) <= floor[x] for x in moved) and all(
            abs(moved[x]) + margin[x] < abs(x - 1) / 2 for x in sides):
        return Verdict.ignored
    return Verdict.untested


# Sections in order of importance, so that a spending cap cuts the least important calls.
_PRIORITY = {"pace": 0, "punct": 1, "value": 2, "level": 3}


def ordered_calls(study: Study, provider: str, limit: int | None = None) -> list[StudyCall]:
    """All of one provider's calls, its models interleaved by importance."""
    found = [c for v in study.vendors if v.provider == provider for c in study_calls(study, v)]

    def rank(c: StudyCall) -> int:
        if c.section == "join":
            return 5 if c.take else 3
        return 4 if c.take or c.section == "seed" else _PRIORITY[c.section]

    found.sort(key=rank)
    return found if limit is None else found[:limit]


class StudyGuard:
    """The study's own caps, on top of the shared guard. Its ledger records what the study spent."""

    def __init__(self, ledger: Path, shared: CostGuard, max_inr: dict[str, float],
                 max_chars: dict[str, int]):
        from ..cost.guard import CostGuard

        self.own = CostGuard(ledger, max_spend_inr=math.inf, max_chars=max_chars)
        self.shared, self.max_inr = shared, max_inr
        self.ledger_path = shared.ledger_path
        self._ids: dict[str, str] = {}

    def spent(self) -> dict[str, tuple[int, float]]:
        """(characters, INR) per provider."""
        rows = {}
        if self.own.ledger_path.exists():
            for line in self.own.ledger_path.read_text("utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    rows[row["id"]] = row  # a settlement replaces its reservation
        out: dict[str, tuple[int, float]] = {}
        for r in rows.values():
            chars, inr = out.get(r["provider"], (0, 0.0))
            out[r["provider"]] = chars + r["chars"], inr + r["cost_inr"]
        return out

    def estimate(self, provider: str, model: str, n_chars: int) -> float:
        return self.shared.estimate(provider, model, n_chars)

    def reserve(self, provider: str, model: str, chars: int, cost_inr: float, request_hash: str = "") -> str:
        from ..cost.guard import OverBudget

        cap = self.max_inr.get(provider)
        if cap is not None and self.spent().get(provider, (0, 0.0))[1] + cost_inr > cap:
            raise OverBudget(f"the study's cap of INR {cap} for {provider} is reached")
        own = self.own.reserve(provider, model, chars, cost_inr, request_hash)
        try:
            key = self.shared.reserve(provider, model, chars, cost_inr, request_hash)
        except BaseException:  # nothing will be sent
            self.own.settle(own, provider, model, 0, 0.0, "not sent", request_hash)
            raise
        self._ids[key] = own
        return key

    def settle(self, key: str, provider: str, model: str, chars: int, cost_inr: float, status: str,
               request_hash: str = "") -> None:
        self.own.settle(self._ids.pop(key), provider, model, chars, cost_inr, status, request_hash)
        self.shared.settle(key, provider, model, chars, cost_inr, status, request_hash)


def collect(calls: Sequence[StudyCall], providers: dict[str, Any], store: CacheStore,
            guard: Any, transcriber: Any = None, log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Synthesise, measure and (for values and pauses) transcribe each call. One record per call.

    A provider is stopped at its first 401, 402, 403 or 429 and at a spending cap; cached answers still load.
    The transcriber is stopped at those codes too, and the clips after that have no transcript.
    """
    from ..audio import read_wav, sha256_file
    from ..cache.store import CacheMiss, CacheStore, cached_synth
    from ..cost.guard import OverBudget

    records, stopped = [], {}
    for c in calls:
        r = c.request
        rec: dict[str, Any] = {
            "provider": r.provider, "model": r.model, "voice": r.voice, "section": c.section,
            "item": c.item, "variant": c.variant, "take": c.take, "language": r.language, "text": r.text,
            "params": r.params, "boundary": c.boundary, "value": c.value, "status": "missing",
        }
        records.append(rec)
        root = store.root / "_repeats" / str(c.take) if c.take else store.root
        # A stopped vendor still answers from the cache.
        mode = "replay" if r.provider in stopped else store.mode
        try:
            result = cached_synth(providers[r.provider], r, CacheStore(root, mode), guard=guard)
        except OverBudget as e:
            stopped[r.provider] = str(e)
            log(f"stop {r.provider}: {e}")
            continue
        except CacheMiss:
            rec["error"] = stopped.get(r.provider, "not in the cache")
            continue
        rec.update(status=result.status.value, code=result.error_code, latency_ms=result.latency_ms,
                   error=result.error_detail, hash=result.request_hash)
        if result.status is not SynthStatus.ok or result.audio_path is None:
            log(f"{r.provider} {r.model} {c.item} {c.variant}: {result.status.value} {result.error_code} "
                f"{(result.error_detail or '')[:300]}")
            if result.error_code in STOP_CODES:
                stopped[r.provider] = f"HTTP {result.error_code}"
                log(f"stop {r.provider}: HTTP {result.error_code}")
            continue
        audio, sr = read_wav(result.audio_path)
        rec.update(measure_clip(audio, sr), audio=str(result.audio_path), sr=sr,
                   audio_sha=sha256_file(result.audio_path))
        words = [(w.text, w.start, w.end) for w in result.provider_timing.words] \
            if result.provider_timing else []
        rec["vendor_words"] = len(words)
        if transcriber and (c.section == "value" or (c.section == "punct" and not words)):
            try:
                heard = transcriber.transcribe(result.audio_path, r.language)
                rec["transcript"] = heard.text
                words = words or [(w.text, w.start, w.end) for w in heard.words]
            except Exception as e:  # noqa: BLE001 - a cap or a refusal must not lose the clips
                log(f"stt {c.item} {c.variant}: {type(e).__name__}: {str(e)[:200]}")
                if getattr(e, "code", None) in STOP_CODES:
                    transcriber = None
                    log(f"stop the transcriber: HTTP {e.code}")
        if c.section == "punct":
            rec["pause_s"] = boundary_pause(audio, sr, words, c.boundary)
    return records


# --- live study: results ------------------------------------------------------------------------------

_MEASURED = {"duration_s": "s", "phonated_s": "s", "pause_total_s": "s", "pause_s": "s",
             "f0_median_hz": "Hz", "level_dbfs": "dBFS", "cut_off": ""}
# The parameter or markup each API offers for each need; a need that is not listed is not offered.
_NATIVE = {
    "sarvam": {"request_pace": "pace", "punctuation_pause": "punctuation", "pronunciation": "dict_id"},
    "elevenlabs": {"request_pace": "speed", "punctuation_pause": "punctuation", "seed": "seed",
                   "continuity": "previous_text,next_text", "word_timings": "with-timestamps",
                   "span_emphasis": "audio tags", "pronunciation": "pronunciation_dictionary_locators"},
}
PAUSE_EFFECT_S = 0.08  # a mark "draws a pause" when it adds this much over the unmarked sentence


def study_rows(records: Sequence[dict[str, Any]]) -> list[ProbeRow]:
    """probe.csv: one row per clip and measure. `param` is the section, `value` the variant."""
    rows = []
    for r in records:
        if r["status"] == "missing":
            continue
        plain = r["section"] == "pace" and r["variant"] == "default"
        common = {
            "provider": r["provider"], "model": r["model"], "voice": r["voice"], "item_id": r["item"],
            "language": r["language"], "status": r["status"], "latency_ms": r.get("latency_ms", 0.0),
            "request_hash": r.get("hash", ""), "error_detail": r.get("error"),
            "param": (REPEAT_PARAM if r["take"] else None) if plain else r["section"],
            "value": (r["take"] or None) if plain else r["variant"] + (f"#{r['take']}" if r["take"] else ""),
        }
        found = [(m, u) for m, u in _MEASURED.items() if m in r]
        if not found:
            rows.append(ProbeRow(measure="none", **common))
        for m, unit in found:
            value = r[m] if r[m] is not None and math.isfinite(r[m]) else None
            rows.append(ProbeRow(measure=m, measured=value, unit=unit, **common))
    return rows


def pace_factors(
    records: Sequence[dict[str, Any]],
) -> tuple[dict[str, dict[float, list[float]]], float | None]:
    """(language -> requested speed -> achieved factors, the spread between identical requests).

    For one provider and model. A sentence's baseline is the median over all its default takes. The spread
    is the median over the repeated sentences of (longest - shortest) / median speaking time, or None when
    no sentence was repeated.
    """
    takes: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if r["section"] == "pace" and r["variant"] == "default" and r["status"] == "ok":
            takes[r["item"]].append(r["phonated_s"])
    spreads = [(max(v) - min(v)) / float(np.median(v)) for v in takes.values() if len(v) > 1]
    factors: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["section"] != "pace" or r["variant"] == "default" or r["status"] != "ok":
            continue
        if r["item"] not in takes:
            continue
        try:
            asked = float(r["variant"])
        except ValueError:
            continue  # a direction in words has no requested number
        base = {"phonated_s": float(np.median(takes[r["item"]]))}
        factors[r["language"]][asked].append(speed_factor(base, r))
    return factors, float(np.median(spreads)) if spreads else None


def _moved(asked: float, achieved: Sequence[float]) -> float:
    """How far the median moved from 1 in the direction asked for; negative: the wrong way."""
    return (float(np.median(achieved)) - 1) * (1 if asked > 1 else -1)


def weak_steps(factors: dict[float, list[float]]) -> list[float]:
    """Requested speeds at which the median achieved less than half of the change asked for."""
    return sorted(x for x, f in factors.items() if f and _moved(x, f) < abs(x - 1) / 2)


def _pace_evidence(records: Sequence[dict[str, Any]]) -> tuple[Verdict, list[str], list[float], str]:
    """(verdict, languages, requested values, evidence) for one model's numeric pace.

    The verdict comes from the sentences of all languages together. A language is listed when its own
    medians at the outermost values agree with it: a few clips each, so not a verdict of their own.
    """
    factors, noise = pace_factors(records)
    if not factors:
        said = [r for r in records if r["section"] == "pace" and r["variant"] != "default"
                and r["status"] == "ok"]
        return Verdict.untested, [], [], (
            f"{len(said)} clips with a direction in words and no repeats to set the noise; see findings.md."
            if said else "No clip.")
    pooled: dict[float, list[float]] = defaultdict(list)
    for f in factors.values():
        for x, v in f.items():
            pooled[x] += v
    verdict = pace_verdict(pooled, noise)
    sides = [min(pooled), max(pooled)]
    languages = []
    for lang, f in sorted(factors.items()):
        if any(not f.get(x) for x in sides):
            continue
        if (verdict is Verdict.works and all(_moved(x, f[x]) > 0.05 for x in sides)) or (
                verdict is Verdict.ignored and all(abs(_moved(x, f[x])) < abs(x - 1) / 2 for x in sides)):
            languages.append(lang)

    def medians(found: dict[float, list[float]]) -> str:
        return ", ".join(
            f"{x:g} gave {float(np.median(v)):.2f} (n={len(v)})" for x, v in sorted(found.items()))

    parts = [f"Achieved speed (speaking time, median) at each requested value: {medians(pooled)}.",
             "No sentence was repeated, so the noise is unknown." if noise is None
             else f"Identical requests differ by {100 * noise:.0f}%."]
    if verdict is Verdict.works:
        weak = [(f"{x:g}", "all languages") for x in weak_steps(pooled)]
        weak += [(f"{x:g}", lang) for lang, f in sorted(factors.items()) for x in weak_steps(f)]
        if weak:
            parts.insert(0, "Partly: less than half of the change asked for at "
                         + ", ".join(f"{x} in {lang}" for x, lang in weak) + ".")
    mine = [r for r in records if r["section"] == "pace" and r["status"] == "ok"]
    cut = sum(bool(r.get("cut_off")) for r in mine)
    if cut:
        kept: dict[float, list[float]] = defaultdict(list)
        for f in pace_factors([r for r in mine if not r.get("cut_off")])[0].values():
            for x, v in f.items():
                kept[x] += v
        parts.append(f"{cut} of {len(mine)} pace clips stop in mid-sound and are counted here; without them: "
                     f"{medians(kept) or 'nothing left to compare'}.")
    return verdict, languages, sorted(pooled), " ".join(parts)


def _punct_gains(records: Sequence[dict[str, Any]]) -> dict[str, list[float]]:
    """language -> per sentence, the pause that a comma and a stop add over the unmarked sentence (s).

    The two marks are fixed in advance: picking the longest of all marks mostly rewards noise.
    """
    found: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for r in records:
        if r["section"] == "punct" and r.get("pause_s") is not None:
            found[r["language"], r["item"]][r["variant"]] = r["pause_s"]
    out: dict[str, list[float]] = defaultdict(list)
    for (lang, _), marks in sorted(found.items()):
        marked = [marks[m] for m in ("comma", "stop") if m in marks]
        if marked and "nothing" in marks:
            out[lang].append(float(np.mean(marked)) - marks["nothing"])
    return out


def punct_pauses(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, list[float]]]:
    """language -> mark -> the pauses in seconds at the varied boundary (located ones only)."""
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["section"] == "punct" and r.get("pause_s") is not None:
            out[r["language"]][r["variant"]].append(r["pause_s"])
    return out


def capability_rows(records: Sequence[dict[str, Any]], probed_on: str) -> list[Any]:
    """One adapt.models.CapabilityRow per (provider, model) in the records and per Need."""
    from ..adapt.models import CapabilityRow, Need

    rows = []
    for provider, model in sorted({(r["provider"], r["model"]) for r in records}):
        mine = [r for r in records if (r["provider"], r["model"]) == (provider, model)]
        ok = [r for r in mine if r["status"] == "ok"]
        for need in Need:
            native = _NATIVE.get(provider, {}).get(need.value)
            verdict, lo, hi, languages = Verdict.untested, None, None, []
            evidence = "Not probed." if native else "The API offers nothing for this."
            if need is Need.request_pace and native:
                verdict, languages, asked, evidence = _pace_evidence(mine)
                if verdict is Verdict.works:
                    lo, hi = min(asked), max(asked)
            elif need is Need.punctuation_pause and native:
                gains = _punct_gains(mine)
                every = [g for found in gains.values() for g in found]
                pooled_marks: dict[str, list[float]] = defaultdict(list)
                for marks in punct_pauses(mine).values():
                    for m, v in marks.items():
                        pooled_marks[m] += v
                by_mark = {m: 1000 * float(np.median(v)) for m, v in pooled_marks.items()}
                evidence = "No clip."
                if by_mark:
                    evidence = "Median pause in ms at one word boundary: " + ", ".join(
                        f"{m} {v:.0f} (n={len(pooled_marks[m])})" for m, v in by_mark.items()) + "."
                middle = float(np.median(every)) if every else 0.0
                if len(every) >= MIN_TEXTS and middle >= PAUSE_EFFECT_S and middle > median_margin(every, 0):
                    verdict = Verdict.works
                    languages = sorted(k for k, v in gains.items() if np.median(v) >= PAUSE_EFFECT_S)
                    lo, hi = round(min(by_mark.values())), round(max(by_mark.values()))
                    evidence += (f" A comma or stop adds a median {1000 * middle:.0f} ms over no mark "
                                 f"({len(every)} sentences).")
            elif need is Need.continuity and native:
                sent = [r for r in mine if r["section"] == "join" and r["variant"] == "context"]
                refused = [r for r in sent if r["status"] == "rejected"]
                if refused:
                    verdict, languages = Verdict.rejected, sorted({r["language"] for r in refused})
                    evidence = f"HTTP {refused[0]['code']} on {len(refused)} requests: {refused[0]['error']}"
                elif sent and any(r["status"] == "ok" for r in sent):
                    evidence = "Accepted (HTTP 200); the audible effect was not measured."
            elif need is Need.seed:
                pairs: dict[str, set[str]] = defaultdict(set)
                count: Counter[str] = Counter()
                for r in ok:
                    if r["section"] == "seed":
                        pairs[r["item"]].add(r["audio_sha"])
                        count[r["item"]] += 1
                both = [i for i, n in count.items() if n > 1]
                if both:
                    same = sum(len(pairs[i]) == 1 for i in both)
                    how = "a fixed seed" if native else "temperature 0.01 (there is no seed)"
                    evidence = (f"With {how}, {same} of {len(both)} pairs of identical requests gave "
                                "identical audio.")
                    if native:
                        verdict = Verdict.works if same == len(both) else Verdict.ignored
                        languages = sorted({r["language"] for r in ok if r["item"] in both})
            elif need is Need.word_timings:
                timed = sum(bool(r.get("vendor_words")) for r in ok)
                evidence = f"{timed} of {len(ok)} answers carried timings."
                if native and ok and timed == len(ok):
                    verdict, languages = Verdict.works, sorted({r["language"] for r in ok})
            rows.append(CapabilityRow(
                provider=provider, model=model, need=need, native=native, verdict=verdict, lo=lo, hi=hi,
                evidence=evidence, probed_on=probed_on if ok else None, languages=languages))
    return rows


def write_results(records: Sequence[dict[str, Any]], out: Path, probed_on: str) -> None:
    """Write probe.csv and capabilities.json. Rows already there for a provider outside `records` stay as
    they are: they record calls to a vendor that the project no longer uses."""
    out.mkdir(parents=True, exist_ok=True)
    clips, table = out / "probe.csv", out / "capabilities.json"
    measured = {r["provider"] for r in records}
    old_clips, old_rows = [], []
    if clips.exists():
        with clips.open(encoding="utf-8", newline="") as f:
            old_clips = [r for r in csv.DictReader(f) if r["provider"] not in measured]
    if table.exists():
        old_rows = [r for r in json.loads(table.read_text("utf-8")) if r["provider"] not in measured]
    _write_csv(study_rows(records), clips)
    with clips.open("a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=list(ProbeRow.model_fields)).writerows(old_clips)
    rows = [r.model_dump(mode="json") for r in capability_rows(records, probed_on)] + old_rows
    table.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", "utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    """Run one provider of the study. The cache mode comes from KIT_CACHE_MODE."""
    import argparse

    from ..cache.store import CacheStore, adapter_version, request_hash
    from ..cost.guard import CostGuard
    from ..providers.registry import get_provider
    from ..stt.registry import get_transcriber

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("provider", choices=["sarvam", "elevenlabs", "report"],
                        help="report: rebuild the result files from the cache, sending nothing")
    parser.add_argument("--plan", default="config/probe_plan.yaml")
    parser.add_argument("--limit", type=int, help="pilot: only the first N calls")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", default="data/probe")
    args = parser.parse_args(argv)
    study = load_plan(args.plan).study
    out = Path(args.out)
    if args.provider == "report":
        store = CacheStore(mode="replay")
        guard = StudyGuard(out / "ledger.jsonl", CostGuard.from_settings(), {}, {})
        records = []
        for name in ("sarvam", "elevenlabs"):
            records += collect(ordered_calls(study, name), {name: get_provider(name)}, store, guard,
                               get_transcriber("sarvam", store=store, guard=guard), log=lambda m: None)
        last = max(json.loads(line)["time"] for line in
                   (out / "ledger.jsonl").read_text("utf-8").splitlines())
        probed = datetime.fromisoformat(last).astimezone().date().isoformat()  # the ledger is in UTC
        write_results(records, out, probed)
        print(Counter(r["status"] for r in records))
        return
    calls = ordered_calls(study, args.provider, args.limit)
    provider = get_provider(args.provider)
    store = CacheStore()
    new = [c for c in calls if store.get(
        args.provider, request_hash(c.request, adapter_version(provider))) is None or c.take]
    chars = sum(len(c.request.text) for c in new)
    print(f"{len(calls)} calls, at most {len(new)} new, {chars} characters, "
          f"INR {sum(provider.estimate_cost(c.request) for c in new):.2f} at list price")
    if args.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    guard = StudyGuard(out / "ledger.jsonl", CostGuard.from_settings(),
                       {"sarvam": 100.0, "sarvam_stt": 15.0}, {"elevenlabs": 6000})
    records = collect(calls, {args.provider: provider}, store, guard,
                      get_transcriber("sarvam", guard=guard))
    print(Counter(r["status"] for r in records), guard.spent())


if __name__ == "__main__":
    main()
