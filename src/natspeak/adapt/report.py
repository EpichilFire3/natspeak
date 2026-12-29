"""Turn a benchmark run folder into the report (design, section 7) and the friction document (section 6).

Every percentage is printed with its counts. Real and simulated rows, and dev and test rows, are never
added together: each pair gets its own part of the report.

A run on a generated set (`docs/eval-plan.md`) is decided by one test, `interval_result`: natural speech
against as written, on the phone line, over the six kinds with digits. A run on data/bench keeps the rule it
was planned with, in `verdict`: the interval and McNemar's test must both agree.
"""

from __future__ import annotations

import csv
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import ceil, comb, sqrt
from pathlib import Path
from typing import Any

from natspeak.adapt.bench_run import (
    ROOT,
    UNSCORED,
    load_clips,
    load_lines,
    load_meta,
    load_rows,
    read_jsonl,
    row_clip_id,
)
from natspeak.adapt.models import BenchRow, Channel, Condition, FrictionEvent, Need, SpanKind, Trace
from natspeak.bench.data import LANGUAGES, BenchItem

Z95 = 1.959963984540054
SOFT_KINDS = (SpanKind.name, SpanKind.address)  # matched by similarity, so also shown apart
COMPARISONS = (("A", Condition.adaptive, Condition.redraw), ("B", Condition.adaptive, Condition.level0))
# The clean phone line is primary, babble secondary (chosen on 24 December 2026, after the pilot).
COMPARISON_CHANNELS = (Channel.phone, Channel.phone_noisy)
COVERAGE_PASS = 0.9
COVERAGE_MIN_SPANS = 5
HAND_CHECK_PER_LANGUAGE = 30
AS_WRITTEN, NATURAL = Condition.level0, Condition.level1  # the two versions of docs/eval-plan.md
PILOT_DATA = "data/bench"
MIN_UNITS = 10  # an interval resampled from fewer sentences than this is not trusted with a verdict
_ON_MISS = {
    "rephrase": "the missed value said another way, delivery unchanged",
    "slow": "the missed span slowed and moved up a rung",
}
_EXHAUSTED = ("max_attempts", "max_cost", "max_latency")
_ORDER = {c.value: i for i, c in enumerate(Condition)} | {c.value: i for i, c in enumerate(Channel)}


# ---------------------------------------------------------------- statistics


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    centre = p + z * z / (2 * n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0.0, (centre - half) / scale), min(1.0, (centre + half) / scale)


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p from the two discordant counts."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2**n)


def bootstrap_difference(
    pairs: dict[str, list[tuple[bool, bool]]], n_boot: int = 4000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile interval of (first - second) share, resampling utterances, not spans."""
    per = [(sum(a - b for a, b in spans), len(spans)) for _, spans in sorted(pairs.items()) if spans]
    if not per:
        return 0.0, 0.0
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        draw = rng.choices(per, k=len(per))
        diffs.append(sum(d for d, _ in draw) / sum(n for _, n in draw))
    diffs.sort()
    return diffs[int(0.025 * n_boot)], diffs[min(n_boot - 1, int(0.975 * n_boot))]


def verdict(only_first: int, only_second: int, lo: float, hi: float) -> str:
    """What may be claimed: a difference needs the bootstrap interval clear of zero and McNemar p < 0.05."""
    if mcnemar_exact(only_first, only_second) < 0.05 and (lo > 0 or hi < 0):
        return "gain" if lo > 0 else "loss"
    return "no difference"


@dataclass(frozen=True)
class Difference:
    """Values missed in the two versions of the same values, and the interval of the difference (shares)."""

    n: int
    written: int
    natural: int
    lo: float
    hi: float
    units: int  # sentences or lines resampled

    @property
    def points(self) -> float:
        return 100 * (self.natural - self.written) / self.n if self.n else 0.0

    def __str__(self) -> str:
        return f"{self.points:+.1f} [{100 * self.lo:+.1f}, {100 * self.hi:+.1f}]" if self.n else "-"


def error_difference(values: Iterable[tuple[str, bool, bool]]) -> Difference:
    """From (sentence or line, missed as written, missed in natural speech) for each value. The interval
    resamples whole sentences, because the lines made from one tend to fail together."""
    by_unit: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for unit, written, natural in values:
        by_unit[unit].append((bool(natural), bool(written)))
    flat = [v for spans in by_unit.values() for v in spans]
    lo, hi = bootstrap_difference(by_unit)
    return Difference(len(flat), sum(w for _, w in flat), sum(n for n, _ in flat), lo, hi, len(by_unit))


def rewritten_name(meta: Mapping[str, Any]) -> str:
    """What to call the second version. Only style v3 is natural speech."""
    style = meta.get("style", "v1")
    return "natural speech" if style == "v3" else f"values as words, style {style}"


def interval_result(d: Difference, name: str = "natural speech") -> str:
    """The plan's winning rule: a version is better if the 95% interval of the difference leaves out zero."""
    if d.units < MIN_UNITS:
        return f"no verdict: fewer than {MIN_UNITS} to resample"
    return f"{name} is better" if d.hi < 0 else "as written is better" if d.lo > 0 else "within noise"


def one_interval_run(meta: Mapping[str, Any]) -> bool:
    """Whether the run is judged by the plan's single interval. A folder that names no data is an old one."""
    return meta.get("data", PILOT_DATA) != PILOT_DATA


def source_lines(
    meta: Mapping[str, Any], clips: Mapping[str, dict], ids: Iterable[str]
) -> dict[str, BenchItem]:
    """The run's lines as its data folder has them, tags included. A line whose text has changed there since
    the run is left out: its tags may describe another line."""
    ids, out = set(ids), {}
    ran = {c["utterance_id"]: c["utterance"]["text"] for c in clips.values()}
    for language in LANGUAGES:
        try:
            lines = load_lines(ROOT / meta.get("data", PILOT_DATA), language)
        except ValueError:  # the folder or the file is gone
            continue
        out |= {x.id: x for x in lines if x.id in ids and x.text == ran.get(x.id, x.text)}
    return out


def resample_units(ids: Iterable[str], tags: Mapping[str, list[str]]) -> tuple[dict[str, str], str]:
    """(line id -> what it is resampled with, "sentence" or "line"). Sentences need a `shape:` tag on every
    line; without that each line stands alone."""
    ids = set(ids)
    shapes = {i: [t for t in tags.get(i, []) if t.startswith("shape:")] for i in ids}
    if ids and all(len(s) == 1 for s in shapes.values()):
        return {i: s[0] for i, s in shapes.items()}, "sentence"
    return {i: i for i in ids}, "line"


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}% ({k}/{n})" if n else "- (0/0)"


def _with_ci(k: int, n: int) -> str:
    if not n:
        return "- (0/0)"
    lo, hi = wilson(k, n)
    return f"{_pct(k, n)} [{100 * lo:.1f}, {100 * hi:.1f}]"


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    body = ["| " + " | ".join(_cell(v) for v in r) + " |" for r in rows]
    if not body:
        return ["None.", ""]
    return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head), *body, ""]


def _csv(path: Path, head: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(head)
        writer.writerows(rows)


def _vendor(r: BenchRow | dict | FrictionEvent) -> str:
    get = r.get if isinstance(r, dict) else lambda k: getattr(r, k)
    voice = get("voice")
    return f"{get('provider')} {get('model')}" + ("" if voice == "default" else f" ({voice})")


def _group(rows: Iterable[BenchRow], key) -> dict[Any, list[BenchRow]]:
    out: dict[Any, list[BenchRow]] = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return out


def _sorted_keys(keys: Iterable[tuple]) -> list[tuple]:
    return sorted(keys, key=lambda t: tuple((_ORDER.get(str(x), 99), str(x)) for x in t))


def _hits(rows: Sequence[BenchRow]) -> int:
    return sum(r.counted_correct for r in rows)


# ---------------------------------------------------------------- the tables


def _matched(rows: list[BenchRow]) -> list[str]:
    head = ["Vendor", "Channel", "Condition", "Spans matched [95% Wilson]", "Without names, addresses",
            "Names and addresses", "Errors", "Unhandled", "With say_twice"]
    out = []
    groups = _group(rows, lambda r: (_vendor(r), r.channel.value, r.condition.value))
    for key in _sorted_keys(groups):
        g = groups[key]
        exact = [r for r in g if r.kind not in SOFT_KINDS]
        soft = [r for r in g if r.kind in SOFT_KINDS]
        out.append([
            *key, _with_ci(_hits(g), len(g)), _pct(_hits(exact), len(exact)), _pct(_hits(soft), len(soft)),
            sum(r.error is not None for r in g), sum(not r.handled for r in g), sum(r.say_twice for r in g),
        ])
    lines = ["### Spans matched, by condition and channel", "",
             "The denominator is every span: errors and unhandled spans count as wrong. `say_twice` rows are "
             "scored on the first reading.", "", *_table(head, out)]
    twice = _group((r for r in rows if r.say_twice and r.correct_full is not None),
                   lambda r: (_vendor(r), r.channel.value, r.condition.value))
    if twice:
        lines += ["#### `say_twice` rows: first reading against the whole audio", "", *_table(
            ["Vendor", "Channel", "Condition", "First reading", "Whole audio"],
            [[*k, _pct(_hits(twice[k]), len(twice[k])),
              _pct(sum(r.correct_full is True for r in twice[k]), len(twice[k]))]
             for k in _sorted_keys(twice)],
        )]
    return lines


def _paired(
    rows: list[BenchRow], first: Condition, second: Condition, channel: Channel
) -> dict[str, list[tuple]]:
    """Per utterance, the (first row, second row) of each span on `channel` that both conditions have."""
    at = {(r.utterance_id, r.span_index, r.condition): r for r in rows if r.channel is channel}
    pairs: dict[str, list[tuple]] = defaultdict(list)
    for (utterance, span, condition), r in at.items():
        other = at.get((utterance, span, second))
        if condition is first and other is not None:
            pairs[utterance].append((r, other))
    return pairs


def _comparisons(rows: list[BenchRow]) -> tuple[list[str], list[list[Any]]]:
    head = ["Vendor", "Channel", "Comparison", "Spans", "Paired set", "First", "Second", "Only first",
            "Only second", "McNemar p", "Difference, points [95% bootstrap over utterances]", "Verdict"]
    out = []
    for vendor, vrows in sorted(_group(rows, _vendor).items()):
        for channel in COMPARISON_CHANNELS:
            for name, first, second in COMPARISONS:
                every = _paired(vrows, first, second, channel)
                heard = {u: [(a, b) for a, b in p if a.duration_s is not None and b.duration_s is not None]
                         for u, p in every.items()}
                for label, pairs in (("all spans", every), ("both sides had audio", heard)):
                    flat = [p for spans in pairs.values() for p in spans]
                    n = len(flat)
                    if not n:
                        continue
                    a = sum(x.counted_correct for x, _ in flat)
                    b = sum(y.counted_correct for _, y in flat)
                    only_a = sum(x.counted_correct and not y.counted_correct for x, y in flat)
                    only_b = sum(y.counted_correct and not x.counted_correct for x, y in flat)
                    lo, hi = bootstrap_difference(
                        {u: [(x.counted_correct, y.counted_correct) for x, y in s] for u, s in pairs.items()}
                    )
                    out.append([
                        vendor, channel.value, f"{name}: {first.value} against {second.value}", n, label,
                        _pct(a, n), _pct(b, n), only_a, only_b, f"{mcnemar_exact(only_a, only_b):.4f}",
                        f"{100 * (a - b) / n:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]",
                        verdict(only_a, only_b, lo, hi),
                    ])
    lines = ["### Comparisons A and B", "",
             "`phone` (the clean phone line) is the primary channel and `phone_noisy` (babble at 10 dB) "
             "secondary. This was chosen after a pilot that used 40 of the 120 test utterances; the design "
             "had first fixed `phone_noisy`. The claim that changing the delivery helps needs A; B also "
             "includes rewriting digits as words. Everything else in this report is exploratory. A gain or a "
             "loss counts only if the bootstrap interval excludes zero and McNemar's p is under 0.05.", "",
             *_table(head, out)]
    return lines, out


def _main_result(
    rows: list[BenchRow], tags: Mapping[str, list[str]], name: str
) -> tuple[list[str], list[list[Any]]]:
    """The one table that decides a run on a generated set."""
    units, unit = resample_units({r.utterance_id for r in rows}, tags)
    out, records = [], []
    for vendor, vrows in sorted(_group(rows, _vendor).items()):
        pairs = [(u, *p) for u, ps in _paired(vrows, NATURAL, AS_WRITTEN, Channel.phone).items() for p in ps]
        for label, soft in (("six kinds with digits", False), ("names and addresses", True)):
            d = error_difference((units[u], not w.counted_correct, not n.counted_correct)
                                 for u, n, w in pairs if (n.kind in SOFT_KINDS) == soft)
            if not d.n:
                continue
            result = "shown apart, no verdict" if soft else interval_result(d, name)
            out.append([vendor, label, d.n, _with_ci(d.written, d.n), _with_ci(d.natural, d.n), d, d.units,
                        result])
            records.append([vendor, label, d.n, d.written, d.natural, f"{d.points:.2f}",
                            f"{100 * d.lo:.2f}", f"{100 * d.hi:.2f}", unit, d.units, result])
    head = ["Vendor", "Values", "N", "As written, not heard [95% Wilson]",
            f"{name.capitalize()}, not heard [95% Wilson]",
            f"Difference, points [95% bootstrap over {unit}s]", f"Different {unit}s", "Result"]
    why = "" if unit == "sentence" else ", because the lines carry no sentence tag"
    lines = ["### Main result: value error rate on the phone line", "",
             "Values not heard, divided by values sent. The first line decides: a version is better if the "
             "95% interval of the difference leaves out zero, otherwise the result is within noise. The "
             f"difference is {name} less as written, so below zero is better. The interval resamples "
             f"whole {unit}s{why}. Everything else in this report is for direction only.", ""]
    lines += _table(head, out) if out else [
        "Not available: the run does not hold both versions on `phone`.", ""]
    return lines, records


def _member_rows(folder: Path, languages: Sequence[str] | None) -> list[BenchRow]:
    """One recogniser's rows in the languages it scored any of, those it left unanswered included."""
    rows = load_rows(folder)
    known = {r.language for r in rows if r.recogniser}
    return [r for r in rows if r.language in known and (not languages or r.language in languages)]


def _panel(
    members: dict[str, list[BenchRow]], panel: list[BenchRow], with_tests: bool = True
) -> list[str]:
    """The panel and each of its recognisers alone, on the primary channel."""
    channel = COMPARISON_CHANNELS[0]
    pairs = [*COMPARISONS, ("exploratory", Condition.level1, Condition.level0)]
    shares, tests = [], []
    for name, rows in {"panel": panel, **members}.items():
        rows = [r for r in rows if r.channel is channel]
        for vendor, vrows in sorted(_group(rows, _vendor).items()):
            groups = _group(vrows, lambda r: r.condition)
            shares += [[name, vendor, c.value, _with_ci(_hits(groups[c]), len(groups[c])),
                        sum(r.error == UNSCORED for r in groups[c])]
                       for c in Condition if c in groups]
            for label, first, second in pairs:
                spans = _paired(vrows, first, second, channel)
                votes = {u: [(x.counted_correct, y.counted_correct) for x, y in s] for u, s in spans.items()}
                flat = [v for s in votes.values() for v in s]
                if not flat:
                    continue
                only_a, only_b = sum(a and not b for a, b in flat), sum(b and not a for a, b in flat)
                lo, hi = bootstrap_difference(votes)
                tests.append([
                    name, vendor, f"{label}: {first.value} against {second.value}", len(flat), only_a, only_b,
                    f"{mcnemar_exact(only_a, only_b):.4f}",
                    f"{100 * (only_a - only_b) / len(flat):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]",
                    verdict(only_a, only_b, lo, hi),
                ])
    tested = _table(["Scored by", "Vendor", "Comparison", "Spans", "Only first", "Only second", "McNemar p",
                     "Difference, points [95% bootstrap over utterances]", "Verdict"], tests)
    return [f"### The panel and each recogniser alone, on `{channel.value}`", "",
            "The panel's rule: more than half of the recognisers that know the language must have matched "
            "the span; a tie or a missing answer is not heard. A recogniser alone covers only its own "
            "languages; a span it gave no answer for counts as missed.", "",
            *_table(["Scored by", "Vendor", "Condition", "Spans matched [95% Wilson]",
                     "Not answered"], shares),
            *(tested if with_tests else [])]


def _coverage(rows: list[BenchRow], simulated: bool) -> tuple[list[str], list[list[Any]]]:
    adaptive = [r for r in rows if r.condition is Condition.adaptive]
    channel = next((c for c in COMPARISON_CHANNELS if any(r.channel is c for r in adaptive)), Channel.phone)
    title = f"### Coverage: (kind, language) cells where `adaptive` matches at least 90% on `{channel.value}`"
    lines = [title, ""]
    records = []
    use = [r for r in adaptive if r.channel is channel]
    if not use:
        return [*lines, "No `adaptive` rows on a phone channel.", ""], records
    for vendor, vrows in sorted(_group(use, _vendor).items()):
        cells = _group(vrows, lambda r: (r.kind, r.language))
        passed = small = 0
        table = []
        for kind in SpanKind:
            line = [kind.value]
            for language in LANGUAGES:
                g = cells.get((kind, language), [])
                k, n = _hits(g), len(g)
                ok = n > 0 and k >= COVERAGE_PASS * n
                passed += ok
                small += n < COVERAGE_MIN_SPANS
                mark = (" pass" if ok else "") + (" *" if n < COVERAGE_MIN_SPANS else "")
                line.append(_pct(k, n) + mark)
                records.append([vendor, simulated, kind.value, language, k, n, ok, n < COVERAGE_MIN_SPANS])
            table.append(line)
        label = "Simulated, not evidence of coverage" if simulated else "Headline"
        lines += [f"**{vendor}. {label}: {passed} of 32 cells pass**; {small} cells have fewer than "
                  f"{COVERAGE_MIN_SPANS} spans (marked *).", "", *_table(["Kind", *LANGUAGES], table)]
    return lines, records


def _effort(rows: list[BenchRow], traces: list[dict]) -> list[str]:
    head = ["Vendor", "Condition", "Utterances", "Added duration (mean)", "Median", "90th percentile",
            "Over 1.6 times", "Cost, INR (total)", "Cost per utterance", "Latency, s (median)",
            "Rewritten or open-loop attempts (mean)", "Budget exhausted", "With say_twice"]
    out = []
    one = {(_vendor(r), r.condition.value, r.utterance_id): r for r in rows}  # per-utterance figures
    groups: dict[tuple, list[BenchRow]] = defaultdict(list)
    for (vendor, condition, _), r in one.items():
        groups[vendor, condition].append(r)
    stops, reference, unknown = {}, {}, set()
    for t in traces:
        if not t["trace"]:
            continue
        who, tries = (_vendor(t), t["condition"], t["utterance_id"]), t["trace"]["attempts"]
        stops[who] = t["trace"]["stop_reason"]
        plain = tries[0] if tries and tries[0]["plan"]["level"] == 0 else None
        if plain and t["condition"] == Condition.adaptive.value and len(tries) > 1:
            reference[who] = plain["cost_inr"], plain["latency_ms"]
        if plain and plain["audio_path"] and not plain["latency_ms"]:  # brought in from elsewhere, not timed
            unknown.add((who[0], who[2]))
    for key in _sorted_keys(groups):
        g = groups[key]
        n = len(g)
        added = [r.duration_s / r.baseline_duration_s - 1 for r in g
                 if r.duration_s is not None and r.baseline_duration_s]
        less = {r.utterance_id: reference.get((*key, r.utterance_id), (0.0, 0.0)) for r in g}
        cost = sum(r.cost_inr - less[r.utterance_id][0] for r in g)
        timed = [r.latency_ms - less[r.utterance_id][1] for r in g if (key[0], r.utterance_id) not in unknown]
        out.append([
            *key, n,
            f"{100 * statistics.fmean(added):+.1f}% ({len(added)}/{n} with audio)" if added else "-",
            f"{100 * statistics.median(added):+.1f}%" if added else "-",
            f"{100 * sorted(added)[ceil(0.9 * len(added)) - 1]:+.1f}%" if added else "-",
            _pct(sum(x > 0.6 + 1e-9 for x in added), len(added)),
            f"{cost:.2f}", f"{cost / n:.3f}",
            f"{statistics.median(timed) / 1000:.2f} (n={len(timed)})" if timed else "-",
            f"{statistics.fmean(r.attempts - ((*key, r.utterance_id) in reference) for r in g):.2f}",
            _pct(sum(stops.get((*key, r.utterance_id)) in _EXHAUSTED for r in g), n),
            sum(r.say_twice for r in g),
        ])
    notes = ["### Added duration, cost, latency and attempts, per utterance", "",
             "Cost is at list price and counts synthesis and the loop's speech-to-text, not the judge. Added "
             "duration is against level 0. The level 0 clip that `adaptive` and `redraw` need as a length "
             "reference is in neither one's cost, latency or attempts."]
    if reference:
        notes[-1] += (f" Making it costs INR {sum(c for c, _ in reference.values()):.2f} for "
                      f"{len(reference)} utterances, once, whichever arms are run.")
    if unknown:
        notes[-1] += (f" The latency figures leave out {len(unknown)} utterances in every arm: their level 0 "
                      "audio was brought in from an earlier run and its latency is not known.")
    return [*notes, "", *_table(head, out)]


def _behaviour(run_dir: Path, traces: list[dict]) -> list[str]:
    """What the loop did, counted from the traces: how often the two closed-loop arms could differ at all."""
    lines: list[str] = []
    for vendor, mine in sorted(_group(traces, _vendor).items()):
        by = {(t["condition"], t["utterance_id"]): t for t in mine if t["trace"]}
        both = [u for c, u in by if c == "adaptive" and ("redraw", u) in by]
        if not both:
            continue

        def tries(condition: str, u: str, by: dict = by) -> list[dict]:
            return [a for a in by[condition, u]["trace"]["attempts"] if a["plan"]["level"] > 0]

        def chosen(condition: str, u: str, by: dict = by) -> dict:
            trace = by[condition, u]["trace"]
            return trace["attempts"][trace["chosen"]]

        def audio(condition: str, u: str, by: dict = by) -> bytes:
            return (run_dir / by[condition, u]["finished"]).read_bytes()

        def heard(condition: str) -> tuple[int, int]:
            cards = [chosen(condition, u)["scorecard"] for u in both]  # noqa: B023
            spans = [s for c in cards if c for s in c["spans"]]
            return sum(s["correct"] is True for s in spans), len(spans)

        both = [u for u in both if all(by[c, u]["finished"] for c in ("adaptive", "redraw"))]
        given_up = [u for u in both if len(tries("adaptive", u)) == 1
                    and by["adaptive", u]["trace"]["stop_reason"] != "passed"]
        again = sum(len(tries("redraw", u)) > 1 for u in given_up)
        total = {c: sum(len(tries(c, u)) for u in both) for c in ("adaptive", "redraw")}
        on_disk = all((run_dir / by[c, u]["finished"]).exists() for c in ("adaptive", "redraw") for u in both)
        lines += [f"**{vendor}**, {len(both)} utterances that ran in both arms:", "",
                  f"- Rewritten attempts made: `adaptive` {total['adaptive']}, `redraw` {total['redraw']}.",
                  f"- `adaptive` stopped after one rewritten attempt that had not passed in {len(given_up)} "
                  "utterances (a missed value with no other way to say it, or a failed signal gate); "
                  f"`redraw` drew again in {again} of those.",
                  f"- `adaptive` handed back the level 0 clip in "
                  f"{sum(chosen('adaptive', u)['plan']['level'] == 0 for u in both)} utterances."]
        if on_disk:
            differs = sum(audio("adaptive", u) != audio("redraw", u) for u in both)
            lines += [f"- The final audio of the two arms differs in {differs} utterances. Comparison "
                      "A can only come from these."]
        lines += ["- In the clips handed back, the loop's own read-back found "
                  + ", ".join("{1} of {2} spans in `{0}`".format(c, *heard(c))
                              for c in ("adaptive", "redraw"))
                  + ".", ""]
    return ["### What the two closed-loop arms did", "", *lines] if lines else []


def _hand_check(rows: list[BenchRow], clips: dict[str, dict]) -> list[list[Any]]:
    """Up to 30 scored misses per language, a fixed random sample, so a person can check the matcher."""
    out = []
    for language in LANGUAGES:
        misses = sorted(
            (r for r in rows
             if r.language == language and r.handled and r.correct is False and r.transcript is not None),
            key=lambda r: (row_clip_id(r), r.span_index),
        )
        picked = random.Random(language).sample(misses, min(HAND_CHECK_PER_LANGUAGE, len(misses)))
        for r in sorted(picked, key=lambda r: (row_clip_id(r), r.span_index)):
            clip = clips.get(row_clip_id(r), {})
            expected = clip["utterance"]["spans"][r.span_index]["value"] if clip else ""
            out.append([language, r.utterance_id, _vendor(r), r.condition.value, r.channel.value,
                        r.kind.value, expected, r.heard or "", r.match_score, r.transcript,
                        clip.get("source", ""), r.simulated])
    return out


# ---------------------------------------------------------------- the report


def _source(meta: dict[str, Any]) -> str:
    """Which lines the run read and how they were worded. An older run recorded neither."""
    lines = "generated dev sentences" if meta["split"] == "dev" else f"`{meta.get('data', 'data/bench')}`"
    said = f"Lines: {lines}. Rewritten wording: style {meta.get('style', 'v1')}."
    if voices := meta.get("line_voices"):
        named = "; ".join(f"{language} {', '.join(names)}" for language, names in voices.items())
        said += f" One voice a line, from its tag ({named})."
    if meta.get("line_speeds"):
        said += " One vendor speed a line, from its tag, the same in every condition."
    return said


def write_report(
    run_dir: Path, out_dir: Path, allow_unscored: bool = False, languages: Sequence[str] | None = None
) -> Path:
    """Write report.md and its CSVs into `out_dir`; returns the report's path.

    Rows nobody has scored are refused, or with `allow_unscored` counted as wrong and said so.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    meta = load_meta(run_dir)
    rows = [r for r in load_rows(run_dir) if not languages or r.language in languages]
    if not rows:
        raise ValueError(f"{run_dir} has no rows to report")
    unscored = sum(r.error == UNSCORED for r in rows)
    if unscored and not allow_unscored:
        raise ValueError(f"{unscored} of {len(rows)} rows are not scored; run `natspeak bench score` first")
    traces = read_jsonl(run_dir / "traces.jsonl")
    clips = load_clips(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    judges = Counter(r.recogniser for r in rows if r.recogniser)
    loops = ", ".join(
        f"{x['name']} ({x.get('model') or 'model not given'})" for x in meta["loop_recognisers"]
    )
    on_miss = meta.get("on_readback_miss", "slow")
    lines = [
        "# Adaptive delivery benchmark", "",
        f"Run {meta['run_id']}, {meta['created']}. {len(rows)} rows (span x condition x channel x vendor). "
        f"Loop recogniser: {loops}. Scored by: "
        f"{', '.join(f'{k} ({v} rows)' for k, v in sorted(judges.items())) or 'nobody'}. "
        f"Audio was made for the `{meta['synth_channel']}` targets. After a read-back miss the loop used "
        f"`on_readback_miss: {on_miss}` ({_ON_MISS[on_miss]}). "
        f"`adaptive` first put level {meta.get('adaptive_start', 0)} to its recogniser. "
        f"Length cap {meta.get('length_cap', 1.6)} times level 0; delivery levers "
        f"{'off' if meta.get('text_only') else 'on'}. Matcher: "
        f"{'strict' if meta.get('strict_match') else 'lenient, the default'}. {_source(meta)}",
        "",
    ]
    if (run_dir / "notes.md").exists():  # what a person must know about this run before its tables
        lines += [(run_dir / "notes.md").read_text("utf-8").strip(), ""]
    if unscored:
        lines += [f"**{unscored} rows are not scored and are counted as wrong below.**", ""]
    if len(judges) > 1:
        lines += ["**More than one scorer: rows from different scorers are added together below.**", ""]

    members = {name: _member_rows(Path(folder), languages) for name, folder in meta.get("panel", {}).items()}
    pools = _group(rows, lambda r: (r.simulated, r.split))
    split_apart = sorted(
        {_vendor(r) for (sim, split), pool in pools.items() if sim for r in pool}
        & {_vendor(r) for (sim, split), pool in pools.items() if not sim for r in pool}
    )
    if split_apart:
        lines += [f"**The rows of {', '.join(split_apart)} are in different parts, real and SIMULATED (a "
                  "simulated loop or scorer made some of them). Conditions in different parts are not "
                  "compared, so comparison A or B can be missing from a part.**", ""]
    comparisons, main, coverage, hand = [], [], [], []
    one_interval = one_interval_run(meta)
    found = source_lines(meta, clips, {r.utterance_id for r in rows}) if one_interval else {}
    tags = {i: x.tags for i, x in found.items()}
    for simulated, split in sorted(pools):
        pool = pools[simulated, split]
        title = "SIMULATED rows" if simulated else "Real rows"
        lines += [f"## {title}, {split} set", ""]
        if simulated:
            lines += ["**Simulation. These numbers test the code and the control logic. They say nothing "
                      "about intelligibility.**", ""]
        if one_interval:
            part, records = _main_result(pool, tags, rewritten_name(meta))
            lines += part
            main += [[simulated, split, *r] for r in records]
        lines += _matched(pool)
        part, records = ([], []) if one_interval else _comparisons(pool)
        lines += part
        if members:
            here = {n: [r for r in m if (r.simulated, r.split) == (simulated, split)]
                    for n, m in members.items()}
            lines += _panel(here, pool, with_tests=not one_interval)
        comparisons += [[simulated, split, *r] for r in records]
        part, records = _coverage(pool, simulated)
        lines += part
        coverage += [[split, *r] for r in records]
        ids = {(r.utterance_id, _vendor(r), r.condition.value) for r in pool}
        here = [t for t in traces if (t["utterance_id"], _vendor(t), t["condition"]) in ids]
        lines += _behaviour(run_dir, here)
        lines += _effort(pool, here)
        hand += _hand_check(pool, clips)

    lines += ["## Hand check: misses", "",
              f"Up to {HAND_CHECK_PER_LANGUAGE} per language and part, picked at random with a fixed seed. "
              "Read the transcript against the expected value: was it really wrong?", ""]
    lines += _table(
        ["Language", "Utterance", "Condition", "Channel", "Kind", "Expected", "Transcript", "Simulated"],
        [[h[0], h[1], h[3], h[4], h[5], h[6], h[9], h[11]] for h in hand],
    )

    _csv(out_dir / "rows.csv", list(BenchRow.model_fields),
         ([r.model_dump(mode="json")[f] for f in BenchRow.model_fields] for r in rows))
    by_key = _group(rows, lambda r: (r.simulated, r.split, _vendor(r), r.channel.value, r.condition.value,
                                     r.language, r.kind.value))
    _csv(out_dir / "matched.csv",
         ["simulated", "split", "vendor", "channel", "condition", "language", "kind", "matched", "spans",
          "wilson_lo", "wilson_hi"],
         ([*k, _hits(g), len(g), *(f"{x:.4f}" for x in wilson(_hits(g), len(g)))]
          for k, g in sorted(by_key.items())))
    _csv(out_dir / "comparisons.csv",
         ["simulated", "split", "vendor", "channel", "comparison", "spans", "paired_set", "first", "second",
          "only_first", "only_second", "mcnemar_p", "difference_points", "verdict"], comparisons)
    if one_interval:
        _csv(out_dir / "main_result.csv",
             ["simulated", "split", "vendor", "values", "n", "missed_as_written", "missed_natural",
              "difference_points", "lo", "hi", "resampled", "units", "result"], main)
    _csv(out_dir / "coverage.csv",
         ["split", "vendor", "simulated", "kind", "language", "matched", "spans", "passes", "few_spans"],
         coverage)
    _csv(out_dir / "hand_check.csv",
         ["language", "utterance_id", "vendor", "condition", "channel", "kind", "expected", "heard",
          "match_score", "transcript", "audio", "simulated"], hand)
    report = out_dir / "report.md"
    report.write_text("\n".join(lines), "utf-8")
    return report


# ---------------------------------------------------------------- friction

_REASONS = {
    "missing": "the API has no such control",
    "ignored": "the API has it and the probe saw no effect",
    "rejected": "the API has it and the request was refused",
    "untested": "documented but not shown to work here: our gap, not the vendor's",
}


def write_friction(
    run_dir: Path, out_path: Path, caps: Any = None, probe_dir: Path | None = None
) -> Path:
    """Write the friction document from a run's events and the capability table."""
    run_dir, out_path = Path(run_dir), Path(out_path)
    if caps is None:
        from natspeak.adapt.capabilities import load_capabilities

        caps = load_capabilities(probe_dir)
    events: list[FrictionEvent] = []
    seen_vendors: dict[str, tuple[str, str, str]] = {}
    for record in read_jsonl(run_dir / "traces.jsonl"):
        seen_vendors[_vendor(record)] = (record["provider"], record["model"], record["voice"])
        if record["trace"]:
            events += Trace.model_validate(record["trace"]).friction

    lines = [
        "# What the vendor APIs expose for critical information in voice calls", "",
        f"Generated from run {load_meta(run_dir)['run_id']}: {len(events)} friction events. An event is one "
        "time the layer wanted a control it could not use. Counts depend on the conditions run; rupees are "
        "list-price extras caused by the workaround. Nothing here was judged by a person's ear.", "",
    ]
    by_vendor = _group(events, _vendor)
    for vendor in sorted(seen_vendors):
        provider, model, voice = seen_vendors[vendor]
        lines += [f"## {vendor}", ""]
        if provider in ("synthetic", "mock"):
            lines += ["**Simulated provider: this says nothing about any real vendor.**", ""]
        needs = _group(by_vendor.get(vendor, []), lambda e: e.need)
        quiet = []
        for need in Need:
            row = _lookup(caps, provider, model, voice, need)
            if need not in needs:
                if row is not None:
                    quiet.append([need.value, row.native or "none", _verdict(row), row.evidence or "-"])
                continue
            g = needs[need]
            lines += [f"### {need.value.replace('_', ' ')}", ""]
            kinds = ", ".join(sorted({e.span_kind.value for e in g if e.span_kind})) or "whole request"
            lines += [f"- **What was needed:** `{need.value}`, in {len({e.utterance_id for e in g})} "
                      f"utterance(s), languages {', '.join(sorted({e.language for e in g}))}, span kinds "
                      f"{kinds}."]
            lines += [f"- **What the API offers:** {'; '.join(sorted({e.offered for e in g}))}"]
            if row is not None:
                measured = ", ".join(row.languages) or "no language"
                span = "" if row.lo is None and row.hi is None else f", range {row.lo} to {row.hi}"
                lines += [f"- **Verdict:** {_verdict(row)} (`{row.native or 'no native control'}`{span}; "
                          f"measured on {measured}). Evidence: {row.evidence or 'none recorded'}"
                          + (f" ({row.probed_on})" if row.probed_on else "")]
            for reason, n in sorted(Counter(e.reason.value for e in g).items()):
                lines += [f"- **Why unusable:** {_REASONS[reason]} ({n} of {len(g)} events)."]
            lines += ["", *_table(
                ["Workaround", "Events", "Extra INR", "Extra latency, s", "CPU s", "Audible risk"],
                [[w, len(x), f"{sum(e.cost_inr for e in x):.2f}",
                  f"{sum(e.latency_ms for e in x) / 1000:.1f}",
                  f"{sum(e.cpu_s for e in x):.1f}",
                  "; ".join(sorted({e.audible_risk for e in x if e.audible_risk})) or "-"]
                 for w, x in sorted(_group(g, lambda e: e.workaround).items())],
            )]
        if quiet:
            lines += ["### Other needs: capability rows with no friction event in this run", "",
                      *_table(["Need", "Native control", "Verdict", "Evidence"], quiet)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), "utf-8")
    return out_path


def _lookup(caps: Any, provider: str, model: str, voice: str, need: Need) -> Any:
    try:
        return caps.lookup(provider, model, voice, need)
    except LookupError:
        return None


def _verdict(row: Any) -> str:
    return "no such control" if row.native is None else row.verdict.value
