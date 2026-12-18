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
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contracts import Capability, ProbeRow, SynthRequest, SynthResult, SynthStatus, TestItem, Verdict
from .measures import measure_clip

if TYPE_CHECKING:
    from ..cache.store import CacheStore
    from ..cost.guard import CostGuard

REPEAT_PARAM = "_repeat"  # marks repeated default runs in probe.csv; never sent to a vendor
# These say something about the account, not about the parameter.
ACCOUNT_CODES = frozenset({401, 402, 403, 407, 408, 429})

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


class ProbePlan(_Plan):
    version: Literal[1] = 1
    variant: Literal["punctuated", "unpunctuated"] = "punctuated"
    targets: list[Target]
    offline_targets: list[Target] = Field(default_factory=list)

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

    text = normalize(item.punctuated, item.language).text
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
        outcomes.append(_outcome(call, provider, stores[call.repeat], guard, syllables[call.item.id]))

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
