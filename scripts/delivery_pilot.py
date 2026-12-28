"""The delivery pilot (out/delivery/CARD.md): make the three arms, assign the split, measure the signal.

Run as `uv run --no-sync python scripts/delivery_pilot.py <command>`:

    show hi-b30 --style v3     the text a style sends (free)
    check                      the new lines against older sets (free)
    make --work <scratch>      clips, manifest.json and measurements.json (paid)
    signal                     the table of signal.md from measurements.json (free)

`plain` is the line as written, `text` level 1 in style v1, `delivery` level 2 (request pace or stitched
spans) in style v2. The speed asked for is worked out from the rate measured on `text`, else on `plain`, as
the loop does. No recogniser is used. Money: set KIT_CACHE_MODE=record and the caps KIT_MAX_SPEND_INR and
KIT_MAX_CHARS_SARVAM. Every answer is cached.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import statistics
import sys
import warnings
from pathlib import Path

import soundfile as sf

from voice_ai.adapt.bench_run import scoring_spec
from voice_ai.adapt.capabilities import load_capabilities
from voice_ai.adapt.checks import evaluate
from voice_ai.adapt.models import TEXT_LEVERS, Attempt, Channel, Lever, ListenerContext
from voice_ai.adapt.policy import make_plan
from voice_ai.adapt.realise import _pieces, realise
from voice_ai.analysis.measures import find_pauses
from voice_ai.analysis.spans import measure_span
from voice_ai.audio import read_wav
from voice_ai.bench.data import LANGUAGES, load, validate
from voice_ai.channel.sim import simulate
from voice_ai.contracts import Utterance
from voice_ai.quality.loudness import normalise_loudness
from voice_ai.timing.aligners import get_aligner

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "data" / "delivery"
OUT = ROOT / "out" / "delivery" / "pilot"
MODEL = {"provider": "sarvam", "model": "bulbul:v4-flash", "voice": "default"}
ARMS = ("plain", "text", "delivery")
SEED = 20261225


def lines(folder: Path = LINES) -> list[Utterance]:
    out = []
    for lang in ("hi", "mr", "gu", "en"):
        for row in (folder / f"{lang}.jsonl").read_text("utf-8").splitlines():
            out.append(Utterance.model_validate({k: v for k, v in json.loads(row).items() if k != "tags"}))
    return out


def answer(kind: str, value: str) -> str:
    if kind == "amount":
        return f"{float(value):.2f}"
    return value


# ---------------------------------------------------------------- checks on the lines


def _bare(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "", text).upper()


def check() -> int:
    """Every value new, every line valid, the mix the card asks for."""
    new = lines()
    problems = validate(new)
    problems = [p for p in problems if "scenario" not in p]
    old_values: dict[tuple[str, str], str] = {}
    haystack: list[tuple[str, str]] = []  # (where, text) of every older line
    for lang in LANGUAGES:
        for u in load(lang):
            haystack.append((u.id, u.text))
            for s in u.spans:
                old_values[str(s.kind), answer(s.kind, s.value) if s.kind == "amount" else s.value] = u.id
    for path in sorted((ROOT / "data" / "testset").glob("*.jsonl")):
        for n, row in enumerate(path.read_text("utf-8").splitlines(), 1):
            haystack.append((f"{path.name}:{n}", " ".join(str(v) for v in json.loads(row).values())))
    seen = {t for _, t in haystack}
    for run in sorted((ROOT / "out" / "bench").glob("*/clips.jsonl")):  # dev lines are only written here
        for row in run.read_text("utf-8").splitlines():
            u = json.loads(row).get("utterance") or {}
            for s in u.get("spans", []):
                value = answer(s["kind"], s["value"]) if s["kind"] == "amount" else s["value"]
                old_values.setdefault((s["kind"], value), f"{run.parent.name}:{u['id']}")
            if u.get("text") and u["text"] not in seen:
                seen.add(u["text"])
                haystack.append((f"{run.parent.name}:{u['id']}", u["text"]))
    for path in sorted((ROOT / "out" / "pilot").glob("utterances_*.json")):
        haystack.append((path.name, path.read_text("utf-8")))
    checked = 0
    mine: set[tuple[str, str]] = set()
    for u in new:
        for s in u.spans:
            key = (str(s.kind), answer(s.kind, s.value))
            surface = u.text[s.char_start : s.char_end]
            checked += 1
            if key in mine:
                problems.append(f"{u.id}: {surface!r} is used twice in the new lines")
            mine.add(key)
            if key in old_values:
                problems.append(f"{u.id}: {surface!r} is in {old_values[key]}")
            if s.kind in ("code", "phone", "amount"):  # also as bare characters anywhere in an older line
                for where, text in haystack:
                    if surface in text or (len(_bare(s.value)) >= 6 and _bare(s.value) in _bare(text)):
                        problems.append(f"{u.id}: {surface!r} appears in the text of {where}")
                        break
    for p in problems:
        print("PROBLEM", p)
    kinds = {k: sum(s.kind == k for u in new for s in u.spans) for k in
             ("code", "phone", "amount", "date", "time", "quantity")}  # fmt: skip
    print(f"{len(new)} lines, {checked} values {kinds}; compared with {len(old_values)} older values and "
          f"{len(haystack)} older texts; problems: {len(problems)}")
    return 1 if problems else 0


# ---------------------------------------------------------------- making the arms


def split(items: list[Utterance], seed: int) -> dict[str, str]:
    """Line id -> the arm it is played in: 16 and 16, balanced within language and first kind.

    Kinds with two lines in a language give one to each arm. The first of the two is the one with written gaps
    (code, phone) or paise (amount); over the four languages it is played twice in each arm. The time and the
    date line of a language go to opposite arms, twice each way.
    """
    rng = random.Random(seed)
    by_id = {u.id: u for u in items}
    out: dict[str, str] = {}
    for kind in ("code", "phone", "amount", "time"):
        arms = ["plain", "plain", "delivery", "delivery"]
        rng.shuffle(arms)
        for lang, arm in zip(("hi", "mr", "gu", "en"), arms, strict=True):
            kinds = (kind, "date") if kind == "time" else (kind,)
            first, second = (i for k in kinds for i in sorted(by_id)
                             if i.startswith(lang) and line_kind(by_id[i]) == k)  # fmt: skip
            out |= {first: arm, second: "delivery" if arm == "plain" else "plain"}
    return out


def line_kind(u: Utterance) -> str:
    kinds = {str(s.kind) for s in u.spans}
    return next(k for k in ("time", "code", "phone", "amount", "date") if k in kinds)


def sent(attempt: Attempt) -> str:
    """The text of the request, or the pieces of a stitched one with the pace each was asked for."""
    plan = attempt.plan
    uses = {u.span_index: u for u in plan.levers if u.lever is Lever.stitch_span}
    if not uses:
        pace = plan.params.get("pace")
        return plan.text + (f" [pace {pace}]" if pace else "")
    out = []
    for p in _pieces(plan, uses):
        pace = f" [pace {p.use.value}]" if p.use and p.use.value else ""
        out.append(plan.text[p.char_start : p.char_end] + pace)
    return " | ".join(out)


def make_line(u: Utterance, work: Path, caps, style: str = "v2") -> dict[str, tuple[Attempt, object]]:
    """The three arms of one line: arm -> (attempt, scorecard with estimated times)."""
    context = ListenerContext()
    done: dict[str, tuple[Attempt, object]] = {}
    baseline, rates = None, {}
    for arm in ARMS:
        level = {"plain": 0, "text": 1, "delivery": 2}[arm]
        how = {"style": style, "rates": rates} if arm == "delivery" else {"style": "v1"}
        plan = make_plan(u, context, level, caps, **MODEL, baseline_s=baseline, **how)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            attempt, timing, _ = realise(plan, u, **MODEL, caps=caps, attempt_index=level, out_dir=work / arm)
            if attempt.audio_path is None:
                raise SystemExit(f"{u.id} {arm}: {attempt.error}. Stopped; what was paid for is cached.")
            card = evaluate(attempt, u, context, timing, baseline, None, force=True)
        if arm == "plain":
            baseline = attempt.duration_s
        rates |= {s.span_index: s.rate for s in card.spans if s.rate}
        done[arm] = attempt, card
    return done


def _with_pauses(attempt: Attempt, u: Utterance) -> dict[int, float]:
    """Units a second over the whole value, its inner pauses counted, on the segmenter's times."""
    audio, sr = read_wav(attempt.audio_path)
    timing = get_aligner("segmenter").align(attempt.audio_path, attempt.plan.text, u.language)
    out = {}
    for s in attempt.plan.spans:
        m = measure_span(audio, sr, timing, s.char_start, s.char_end)
        if m.duration_s > 0:
            out[s.span_index] = s.units / m.duration_s
    return out


def _from_cuts(attempt: Attempt) -> dict[int, dict]:
    """For a stitched value, what the cuts themselves say, with no segmenter: the silence put before it, and
    the shortest of its n - 1 longest inner silences, n being its groups (a guess at which ones they are)."""
    plan, joins = attempt.plan, attempt.joins_s
    uses = {u.span_index: u for u in plan.levers if u.lever is Lever.stitch_span}
    if not uses or not joins:
        return {}
    audio, sr = read_wav(attempt.audio_path)
    silences = find_pauses(audio, sr, min_s=0.05)
    edges = [0.0, *joins, len(audio) / sr]
    out = {}
    for k, piece in enumerate(_pieces(plan, uses)):
        if piece.span is None:
            continue
        start, end = edges[2 * k], edges[2 * k + 1]
        inner = sorted((b - a for a, b in silences if a > start + 0.03 and b < end - 0.03), reverse=True)
        gaps = len(piece.span.groups) - 1
        out[piece.span.span_index] = {
            "cut_before_ms": 1000 * (start - edges[2 * k - 1]) if k else None,
            "cut_group_ms": 1000 * inner[gaps - 1] if 0 < gaps <= len(inner) else 0.0 if gaps > 0 else None,
        }
    return out


def measured(u: Utterance, done: dict) -> list[dict]:
    rows = []
    for arm, (attempt, card) in done.items():
        overall, cuts = _with_pauses(attempt, u), _from_cuts(attempt)
        clicks = next((c for c in card.checks if c.name == "clicks"), None)
        for s in card.spans:
            span = next(x for x in attempt.plan.spans if x.span_index == s.span_index)
            rows.append({
                "id": u.id, "lang": u.id[:2], "arm": arm, "index": s.span_index, "kind": str(s.kind),
                "units": span.units, "rate": s.rate, "rate_with_pauses": overall.get(s.span_index),
                **cuts.get(s.span_index, {}), "max_rate": span.target.max_rate,
                "before_ms": s.pause_before_ms, "group_ms": s.min_group_pause_ms,
                "after_ms": s.pause_after_ms, "target_before_ms": span.target.pause_before_ms,
                "target_group_ms": span.target.group_pause_ms,
                "n_groups": len(span.groups), "duration_s": attempt.duration_s, "length": card.length_ratio,
                "clicks_ok": None if clicks is None else clicks.passed, "cost_inr": attempt.cost_inr,
                "requests": len(attempt.request_hashes),
                "levers": sorted({u.lever.value for u in attempt.plan.levers if u.lever not in TEXT_LEVERS}),
            })  # fmt: skip
    return rows


def write_phone(attempt: Attempt, line_id: str, path: Path) -> None:
    """Loudness and channel exactly as the benchmark finished its clips; 8 kHz 16-bit FLAC."""
    audio, sr = read_wav(attempt.audio_path)
    line, rate = simulate(normalise_loudness(audio, sr), sr, scoring_spec(Channel.phone, line_id))
    peak = float(abs(line).max(initial=0.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, line * (0.99 / peak) if peak > 1 else line, rate, subtype="PCM_16")


def make(out: Path, work: Path, only: str | None) -> None:
    items = lines()
    arms = split(items, SEED)
    caps = load_capabilities()
    records, rows = [], []
    for u in items:
        if only and not re.search(only, u.id):
            continue
        done = make_line(u, work / u.id, caps)
        clips = {arm: f"audio/{u.id}.{arm}.phone.flac" for arm in ARMS}
        for arm, (attempt, _) in done.items():
            write_phone(attempt, u.id, out / clips[arm])
        rows += measured(u, done)
        records.append({
            "id": u.id, "lang": u.id[:2], "text": u.text, "play_arm": arms[u.id],
            "values": [
                {"index": i, "kind": str(s.kind), "written": u.text[s.char_start : s.char_end], "ask": True,
                 "answer": answer(s.kind, s.value)}
                for i, s in enumerate(u.spans)
            ],
            "clips": clips, "sent": {arm: sent(a) for arm, (a, _) in done.items()},
        })  # fmt: skip
        shutil.rmtree(work / u.id, ignore_errors=True)
        print(u.id, {a: round(d[0].duration_s, 2) for a, d in done.items()}, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "delivery-pilot/1", "run": "pilot-1",
        "provider": MODEL["provider"], "model": MODEL["model"],
        "channel": "phone", "seed": SEED, "lines": records,
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", "utf-8")
    (out / "measurements.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0) + "\n", "utf-8")


# ---------------------------------------------------------------- signal.md


def _median(values: list, digits: int = 1) -> str:
    known = [v for v in values if v is not None]
    if not known:
        return "-"
    some = "" if len(known) == len(values) else f" ({len(known)})"
    return f"{statistics.median(known):.{digits}f}{some}"


def table(rows: list[dict]) -> list[str]:
    out = ["| Kind | Arm | n | Rate, units a second | The same, pauses counted | Pause before, ms | "
           "Shortest group pause, ms | Pause after, ms |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for kind in ("code", "phone", "amount", "date", "time", "quantity"):
        for arm in ARMS:
            r = [x for x in rows if x["kind"] == kind and x["arm"] == arm]
            if not r:
                continue
            cells = [_median([x["rate"] for x in r]), _median([x["rate_with_pauses"] for x in r]),
                     _median([x["before_ms"] for x in r], 0),
                     _median([x["group_ms"] for x in r if x["n_groups"] > 1], 0),
                     _median([x["after_ms"] for x in r], 0)]  # fmt: skip
            out.append(f"| {kind} | {arm} | {len(r)} | " + " | ".join(cells) + " |")
    return out


def lengths(rows: list[dict], arm: str) -> list[float]:
    return list({x["id"]: x["length"] for x in rows if x["arm"] == arm}.values())


def summary(rows: list[dict]) -> list[str]:
    """The figures signal.md quotes beside the table."""
    out = []
    for arm in ("text", "delivery"):
        v = lengths(rows, arm)
        out.append(f"Median length of {arm} against plain: {statistics.median(v):.2f} times")
        out.append(f"  range {min(v):.2f} to {max(v):.2f}, over 1.6: {sum(x > 1.6 for x in v)} of {len(v)}")
    ours = [x for x in rows if x["arm"] == "delivery"]
    for kind in ("code", "phone", "amount"):
        r = [x for x in ours if x["kind"] == kind]
        gaps = [x["cut_group_ms"] for x in r if x.get("cut_group_ms") is not None]
        out.append(f"cuts, {kind}: before {_median([x.get('cut_before_ms') for x in r], 0)} ms, group "
                   f"{_median(gaps, 0)} ms, each {[round(g) for g in gaps]}")  # fmt: skip
    for arm in ARMS:
        r = [x for x in rows if x["arm"] == arm and x["kind"] in ("code", "phone")]
        rates = [x["rate"] for x in r]
        out.append(f"codes and phones, {arm}: median {statistics.median(rates):.2f} digits a second, "
                   f"{min(rates):.1f} to {max(rates):.1f}; at or under the target "
                   f"{sum(x['rate'] <= x['max_rate'] for x in r)} of {len(r)}")  # fmt: skip
        every = {x["id"]: x for x in rows if x["arm"] == arm}.values()
        out.append(f"requests {arm}: {sum(x['requests'] for x in every)}, "
                   f"INR {sum(x['cost_inr'] for x in every):.2f}")  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    show = sub.add_parser("show")
    show.add_argument("ids", nargs="+")
    show.add_argument("--style", choices=("v1", "v2", "v3"), default="v1")
    show.add_argument("--level", type=int, default=1)
    sub.add_parser("check")
    mk = sub.add_parser("make")
    mk.add_argument("--out", type=Path, default=OUT)
    mk.add_argument("--work", type=Path, required=True, help="a scratch folder for full-band audio")
    mk.add_argument("--only", help="a regular expression on line ids")
    sub.add_parser("signal")
    a = ap.parse_args(argv)
    if a.do == "check":
        return check()
    if a.do == "make":
        make(a.out, a.work, a.only)
    elif a.do == "signal":
        rows = json.loads((OUT / "measurements.json").read_text("utf-8"))
        print("\n".join(table(rows) + summary(rows)))
    elif a.do == "show":
        every = {u.id: u for lang in LANGUAGES for u in load(lang)}
        if LINES.exists():
            every |= {u.id: u for u in lines()}
        for i in a.ids:
            context, caps = ListenerContext(), load_capabilities()
            plan = make_plan(every[i], context, a.level, caps, **MODEL, style=a.style)
            print(f"{i}\n  {every[i].text}\n  {plan.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
