"""Do the delivery levers do what they are asked on real vendor audio? Card: out/fidelity/CARD.md.

    uv run python scripts/delivery_fidelity.py STEP [--lines hi-b01,en-b01]

    warp     makes W1 to W3 from cached ElevenLabs answers (free)
    stitch   makes S1; buys Sarvam speech in record mode
    hear     puts every clip to Sarvam speech-to-text; buys in record mode
    measure  writes measurements.csv and prints the card's verdicts
    pace     writes pace.csv from the pilot's clips
    report   prints the verdicts only
    context  prints natural rates to read the verdicts against (added after the first measurement)

The levers run through the product's own `realise`. Everything that judges them is measured here, from the
signal, with a silence detector that shares no code with the warp or stitch.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/dev/shm/va-fidelity/work")
OUT = ROOT / "out" / "fidelity"
KINDS = {"amount", "phone", "code", "date"}
LANGUAGES = ("hi", "mr", "gu", "en")
VENDORS = {
    "elevenlabs": ("eleven_v4", ROOT / "out/bench/test-eleven-v4/traces.jsonl", "E0"),
    "sarvam": ("bulbul:v3", ROOT / "out/bench/test-sarvam/traces.jsonl", "S0"),
}
BEFORE_MS, AFTER_MS, STRETCH = 300, 200, 1.15
STOP_PAUSE_MS, COMMA_PAUSE_MS = 400, 200  # what the stitch keeps at punctuation, by design
FRAME_S, HOP_S, DROP_DB, MIN_SILENCE_S = 0.005, 0.001, 35.0, 0.020
EDGE_WINDOW_S = 0.050
STEP_WINDOW_S = 0.005
ORDER = ("S1", "W3", "W1", "W2")  # speech-to-text is bought in this order
BEFORE = {"W1": "E0", "W2": "E0", "W3": "E0", "S1": "S0"}


# --- The measuring side: arithmetic on signals, nothing from the kit ---------------------------------


def levels(x: np.ndarray, sr: int) -> np.ndarray:
    """RMS level in dB of 5 ms frames, one every 1 ms. Frame i covers i ms to i + 5 ms."""
    win, hop = round(FRAME_S * sr), round(HOP_S * sr)
    if len(x) < win:
        return np.zeros(0)
    total = np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=np.float64) ** 2)])
    at = np.arange(0, len(x) - win + 1, hop)
    return 10 * np.log10(np.maximum(total[at + win] - total[at], 0.0) / win + 1e-12)


def silences(x: np.ndarray, sr: int, drop_db: float = DROP_DB) -> list[tuple[float, float]]:
    """Stretches of 20 ms or more whose every frame is `drop_db` below the clip's 95th percentile frame."""
    db = levels(x, sr)
    if not db.size:
        return []
    quiet = np.concatenate([[False], db < np.percentile(db, 95) - drop_db, [False]])
    change = np.flatnonzero(quiet[1:] != quiet[:-1])
    hop = round(HOP_S * sr) / sr
    # The stretch runs from the first quiet frame's start to the last one's end.
    found = [(a * hop, (b - 1) * hop + FRAME_S) for a, b in zip(change[::2], change[1::2], strict=True)]
    return [(a, b) for a, b in found if b - a >= MIN_SILENCE_S - 1e-9]


def silence_at(found: list[tuple[float, float]], lo: float, hi: float) -> tuple[float, float] | None:
    """The longest silence that touches lo to hi, give or take the 50 ms window."""
    near = [s for s in found if s[0] <= hi + EDGE_WINDOW_S and s[1] >= lo - EDGE_WINDOW_S]
    return max(near, key=lambda s: s[1] - s[0], default=None)


def length_ms(silence: tuple[float, float] | None) -> float:
    return 0.0 if silence is None else 1000 * (silence[1] - silence[0])


def sound_bounds(x: np.ndarray, sr: int) -> tuple[float, float]:
    """Where the clip's sound starts and ends, in seconds."""
    db = levels(x, sr)
    loud = np.flatnonzero(db >= np.percentile(db, 95) - DROP_DB)
    hop = round(HOP_S * sr) / sr
    return float(loud[0] * hop + FRAME_S), float(loud[-1] * hop)


def stretch_of(before_s: float, after_s: float, pause_change_s: float, value_s: float) -> float:
    """How much longer the value became, as a share of its own length."""
    return (after_s - before_s - pause_change_s) / value_s


def step_ratio(x: np.ndarray, sr: int, at: float) -> float:
    """Largest sample-to-sample step within 5 ms of `at`, over the clip's 99.9th percentile step."""
    steps = np.abs(np.diff(np.asarray(x, dtype=np.float64)))
    a, b = max(0, round((at - STEP_WINDOW_S) * sr)), round((at + STEP_WINDOW_S) * sr)
    top = np.percentile(steps, 99.9)
    near = steps[a:b]
    return float(near.max() / top) if near.size and top > 0 else 0.0


def envelope_match(before: np.ndarray, after: np.ndarray, sr: int, head_s: float, tail_s: float) -> float:
    """Lower of two correlations of the level envelope: the first `head_s`, and the last `tail_s`."""
    scores = []
    for seconds, cut in ((head_s, lambda x, n: x[:n]), (tail_s, lambda x, n: x[-n:])):
        n = round(seconds * sr)
        if seconds < 0.2 or n > min(len(before), len(after)):
            continue
        a, b = (np.maximum(levels(cut(x, n), sr), -60.0) for x in (before, after))
        if a.std() > 0 and b.std() > 0:
            scores.append(float(np.corrcoef(a, b)[0, 1]))
    return min(scores, default=float("nan"))


def median_f0(x: np.ndarray, sr: int) -> float:
    """Median pitch in Hz of the voiced frames, by Praat; nan if there are none."""
    import parselmouth

    if len(x) < 0.06 * sr:
        return float("nan")
    hz = parselmouth.Sound(np.asarray(x, dtype=np.float64), sr).to_pitch(0.005, 75.0, 500.0)
    voiced = hz.selected_array["frequency"]
    voiced = voiced[voiced > 0]
    return float(np.median(voiced)) if voiced.size else float("nan")


def semitones(a: float, b: float) -> float:
    return float(12 * np.log2(b / a)) if a > 0 and b > 0 else float("nan")


def rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-12))


def summary(errors: list[float]) -> dict[str, float]:
    e = np.abs(np.asarray(errors, dtype=float))
    return {"n": len(e), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
            "within50": float(np.mean(e <= 50.0))}  # fmt: skip


# --- The making side: the product's own path ----------------------------------------------------------


def lines(only: str | None = None) -> list[tuple[dict, int]]:
    """(utterance, index of its value): the first five lines per language that have such a value."""
    chosen = []
    for code in LANGUAGES:
        items = [json.loads(s) for s in (ROOT / f"data/bench/{code}.jsonl").open(encoding="utf-8")]
        with_value = [
            (u, next(i for i, s in enumerate(u["spans"]) if s["kind"] in KINDS))
            for u in items if any(s["kind"] in KINDS for s in u["spans"])
        ]  # fmt: skip
        chosen += with_value[:5]
    wanted = only.split(",") if only else None
    return [(u, i) for u, i in chosen if wanted is None or u["id"] in wanted]


def level1_plan(vendor: str, utterance_id: str):
    from voice_ai.adapt.models import Plan

    for text in VENDORS[vendor][1].open(encoding="utf-8"):
        row = json.loads(text)
        if row["utterance_id"] == utterance_id and row["condition"] == "level1":
            return Plan.model_validate(row["trace"]["attempts"][-1]["plan"])
    raise LookupError(f"{utterance_id} has no level 1 clip from {vendor}")


def lever_plan(plan, span_index: int, condition: str):
    """The level 1 plan with one more lever on one value. Its pauses are the card's, not the policy's."""
    from voice_ai.adapt.models import Lever, LeverUse, Plan

    uses = {
        "W1": [(Lever.warp_pause, None)],
        "W2": [(Lever.warp_rate, 1 / STRETCH)],
        "W3": [(Lever.warp_rate, 1 / STRETCH), (Lever.warp_pause, None)],
        "S1": [(Lever.stitch_span, None)],
    }[condition]
    data = plan.model_dump()
    data["level"] = 2 if condition == "S1" else 3
    for span in data["spans"]:
        if span["span_index"] == span_index:
            span["target"] |= {"pause_before_ms": BEFORE_MS, "pause_after_ms": AFTER_MS, "group_pause_ms": 0}
    data["levers"] += [LeverUse(lever=u, span_index=span_index, value=v).model_dump() for u, v in uses]
    return Plan.model_validate(data)


def make(vendor: str, conditions: tuple[str, ...], only: str | None) -> None:
    from voice_ai.adapt.capabilities import load_capabilities
    from voice_ai.adapt.realise import realise
    from voice_ai.contracts import Utterance

    caps = load_capabilities()
    model, _, plain = VENDORS[vendor]
    for u, index in lines(only):
        utterance = Utterance.model_validate({k: v for k, v in u.items() if k != "tags"})
        base = level1_plan(vendor, utterance.id)
        for condition in (plain, *conditions):
            plan = base if condition == plain else lever_plan(base, index, condition)
            attempt, _, _ = realise(
                plan, utterance, provider=vendor, model=model, caps=caps, attempt_index=0,
                out_dir=WORK / condition,
            )  # fmt: skip
            save(
                utterance.id,
                condition,
                {
                    "vendor": vendor,
                    "span_index": index,
                    "attempt": attempt.model_dump(mode="json"),
                },
            )
            print(condition, utterance.id, attempt.status, attempt.error or f"{attempt.duration_s:.2f} s")
            if attempt.error and any(f"{code}" in attempt.error[:4] for code in (401, 402, 403, 429)):
                sys.exit("the vendor refused the account: stopped")
            if attempt.error and "over budget" in attempt.error:
                sys.exit("spend cap reached: stopped")


def save(utterance_id: str, condition: str, record: dict) -> None:
    path = WORK / "records" / f"{utterance_id}.{condition}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text("utf-8")) if path.exists() else {}
    path.write_text(json.dumps(old | record, ensure_ascii=False), "utf-8")


def load(utterance_id: str, condition: str) -> dict | None:
    path = WORK / "records" / f"{utterance_id}.{condition}.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def hear_all(only: str | None) -> None:
    from voice_ai.adapt.checks import RecogniserFailed, hear
    from voice_ai.adapt.models import Plan
    from voice_ai.adapt.recognisers import stt_recogniser
    from voice_ai.contracts import Utterance
    from voice_ai.text.entities import match

    recogniser = stt_recogniser("sarvam")
    chosen = lines(only)
    for condition in ("S0", "E0", *ORDER):
        for u, index in chosen:
            record = load(u["id"], condition)
            if record is None or record["attempt"]["audio_path"] is None:
                continue
            utterance = Utterance.model_validate({k: v for k, v in u.items() if k != "tags"})
            plan = Plan.model_validate(record["attempt"]["plan"])
            try:
                heard = hear(Path(record["attempt"]["audio_path"]), utterance, plan, [], "phone", recogniser)
            except RecogniserFailed as e:
                sys.exit(f"{condition} {u['id']}: {str(e)[:200]}")
            value = u["spans"][index]
            found = {
                name: match(value["kind"], value["value"], heard.text, u["language"], strict=strict).found
                for name, strict in (("lenient", False), ("strict", True))
            }
            save(u["id"], condition, {"transcript": heard.text, **found})
            print(condition, u["id"], found)


# --- Measuring the made clips -------------------------------------------------------------------------


def cached_answer(vendor: str, digest: str) -> dict:
    return json.loads((ROOT / "cache" / vendor / digest / "response.json").read_text("utf-8"))


def value_times(words: list[dict], start: int, end: int) -> dict[str, float | None]:
    """From the vendor's word times: the value's start and end, and the words on either side of it."""
    inside = [w for w in words if w["char_start"] < end and w["char_end"] > start]
    before = [w for w in words if w["char_end"] <= start]
    after = [w for w in words if w["char_start"] >= end]
    return {
        "start": inside[0]["start"], "end": inside[-1]["end"],
        "previous_end": before[-1]["end"] if before else None,
        "next_start": after[0]["start"] if after else None,
    }  # fmt: skip


def edge_windows(times: dict, before_s: float, after_s: float) -> dict[str, tuple[float, float]]:
    """Where to look in a clip of `after_s`: the first edge from its start, the second from its end."""
    found = {}
    if times["previous_end"] is not None:
        found["before"] = times["previous_end"], times["start"]
    if times["next_start"] is not None:
        shift = after_s - before_s
        found["after"] = times["end"] + shift, times["next_start"] + shift
    return found


def piece_windows(pieces: list[tuple[np.ndarray, int]], clip_s: float, value_piece: int) -> dict:
    """The same for a stitched clip, from the vendor's own pieces: sound ends here, sound starts there."""
    found = {}
    if value_piece > 0:
        x, sr = pieces[0]
        end = sound_bounds(x, sr)[1]
        found["before"] = end, end
    if value_piece < len(pieces) - 1:
        x, sr = pieces[-1]
        start = clip_s - (len(x) / sr - sound_bounds(x, sr)[0])
        found["after"] = start, start
    return found


def stitch_target(text_before: str, asked: float) -> float:
    ending = text_before.rstrip()[-1:]
    kept = STOP_PAUSE_MS if ending in "।॥.?!…" else COMMA_PAUSE_MS if ending in ",;:—–" else 0
    return max(asked, kept)


FIELDS = [
    "line", "condition", "status", "clip_s", "before_clip_s", "value_s",
    "pause_before_ms", "target_before_ms", "original_before_ms",
    "pause_after_ms", "target_after_ms", "original_after_ms",
    "pause_before_ms_30db", "pause_before_ms_40db", "pause_after_ms_30db", "pause_after_ms_40db",
    "stretch", "outside_match", "value_pitch_st", "kit_clicks", "kit_clicks_before_clip",
    "step_ratio", "step_ratio_before_clip", "step_clicks",
    "join1_level_db", "join1_pitch_st", "join2_level_db", "join2_pitch_st",
    "found_lenient", "found_strict", "found_lenient_before", "found_strict_before",
]  # fmt: skip


def measure_all() -> list[dict]:
    from voice_ai.audio import read_wav

    rows = []
    for u, index in lines():
        for condition in ("W1", "W2", "W3", "S1"):
            record, plain = load(u["id"], condition), load(u["id"], BEFORE[condition])
            if record is None or plain is None:
                continue
            row = {"line": u["id"], "condition": condition, "status": record["attempt"]["status"]}
            rows.append(row)
            for name in ("lenient", "strict"):
                row[f"found_{name}"], row[f"found_{name}_before"] = record.get(name), plain.get(name)
            if record["attempt"]["audio_path"] is None:
                continue
            x, sr = read_wav(record["attempt"]["audio_path"])
            x0, _ = read_wav(plain["attempt"]["audio_path"])
            measure_one(row, record, x, x0, sr, condition, index)
    return rows


def measure_one(row, record, x, x0, sr, condition, index) -> None:
    from voice_ai.audio import read_wav
    from voice_ai.quality.clicks import find_clicks

    attempt = record["attempt"]
    plan, joins = attempt["plan"], attempt["joins_s"]
    span = next(s for s in plan["spans"] if s["span_index"] == index and not s["occurrence"])
    clip_s, clip0_s = len(x) / sr, len(x0) / sr
    row |= {"clip_s": clip_s, "before_clip_s": clip0_s}
    asked = {"before": BEFORE_MS, "after": AFTER_MS}
    found = {drop: silences(x, sr, drop) for drop in (DROP_DB, 30.0, 40.0)}
    times = None

    if condition == "S1":
        pieces = [read_wav(ROOT / "cache/sarvam" / h / "audio.wav") for h in attempt["request_hashes"]]
        ends_text = not any(c.isalnum() for c in plan["text"][span["char_end"] :])
        where = piece_windows(pieces, clip_s, len(pieces) - 1 if ends_text else len(pieces) - 2)
        heads = {"before": plan["text"][: span["char_start"]],
                 "after": plan["text"][: span["char_end"] + 1]}  # fmt: skip
        target = {k: stitch_target(heads[k], asked[k]) for k in where}
    else:
        words = cached_answer("elevenlabs", attempt["request_hashes"][0])["provider_timing"]["words"]
        times = value_times(words, span["char_start"], span["char_end"])
        where = edge_windows(times, clip0_s, clip_s)
        there = silences(x0, sr)
        original = {
            k: length_ms(silence_at(there, *w)) for k, w in edge_windows(times, clip0_s, clip0_s).items()
        }
        target = {k: max(asked[k], original[k]) for k in where}
        row |= {f"original_{k}_ms": v for k, v in original.items()}
        row["value_s"] = times["end"] - times["start"]

    here = {k: silence_at(found[DROP_DB], *w) for k, w in where.items()}
    if condition != "W2":
        for k, w in where.items():
            row[f"pause_{k}_ms"], row[f"target_{k}_ms"] = length_ms(here[k]), target[k]
            for drop in (30, 40):
                row[f"pause_{k}_ms_{drop}db"] = length_ms(silence_at(found[float(drop)], *w))
    if condition in ("W2", "W3"):
        added = 0.0
        if condition == "W3":
            added = sum(length_ms(here[k]) - original[k] for k in where) / 1000
        row["stretch"] = stretch_of(clip0_s, clip_s, added, row["value_s"])
        # In the new clip the value runs from its old start (plus the first pause) to its old end.
        a0, b0 = round(times["start"] * sr), round(times["end"] * sr)
        a1 = round((here["before"][1] if condition == "W3" and here.get("before") else times["start"]) * sr)
        late = (
            here["after"][0] if condition == "W3" and here.get("after") else times["end"] + clip_s - clip0_s
        )
        row["value_pitch_st"] = semitones(median_f0(x0[a0:b0], sr), median_f0(x[a1 : round(late * sr)], sr))
    if times:
        head = max(0.0, (times["previous_end"] or 0.0) - 0.05)
        tail = max(0.0, clip0_s - (times["next_start"] or clip0_s) - 0.05)
        row["outside_match"] = envelope_match(x0, x, sr, head, tail)

    row["kit_clicks"] = len(find_clicks(x, sr, joins))
    row["kit_clicks_before_clip"] = len(find_clicks(x0, sr))
    if condition == "W2":
        points = {"before": [times["start"]], "after": [times["end"] + clip_s - clip0_s]}
    else:
        points = {k: [*here[k]] if here[k] else [] for k in where}
        for join in joins:
            points[min(where, key=lambda k: abs(np.mean(where[k]) - join))].append(join)
    now = {k: max((step_ratio(x, sr, t) for t in p), default=0.0) for k, p in points.items()}
    was = dict.fromkeys(points, 0.0)
    if times:  # Sarvam gives no times, so there is no matching edge in its "before" clip
        edge = {
            "before": (times["previous_end"], times["start"]),
            "after": (times["end"], times["next_start"]),
        }
        was = {k: max(step_ratio(x0, sr, t) for t in edge[k] if t is not None) for k in points}
    row["step_ratio"], row["step_ratio_before_clip"] = max(now.values()), max(was.values())
    row["step_clicks"] = sum(now[k] > 1.0 and was[k] <= 1.0 for k in now)

    if condition == "S1":
        n = round(0.2 * sr)
        for i, k in enumerate(("before", "after"), 1):
            if not here.get(k):
                continue
            left, right = x[: round(here[k][0] * sr)][-n:], x[round(here[k][1] * sr) :][:n]
            row[f"join{i}_level_db"] = rms_db(right) - rms_db(left)
            row[f"join{i}_pitch_st"] = semitones(median_f0(left, sr), median_f0(right, sr))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fields)
        out.writeheader()
        for row in rows:
            out.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})


def pace_all() -> None:
    """S2: the pilot's `pace` 0.8 clips over its default clips, whole and from first to last sound."""
    from voice_ai.audio import read_wav

    rows = []
    for slow in sorted((ROOT / "out/pilot/audio").glob("*/*/sarvam__slow__clean.wav")):
        plain = slow.with_name("sarvam__default__clean.wav")
        row = {"language": slow.parts[-3], "line": slow.parts[-2]}
        sizes = []
        for name, path in (("default", plain), ("slow", slow)):
            x, sr = read_wav(path)
            a, b = sound_bounds(x, sr)
            row[f"{name}_s"], row[f"{name}_sound_s"] = len(x) / sr, b - a
            sizes.append(sr)
        assert sizes[0] == sizes[1]
        row["ratio"] = row["slow_s"] / row["default_s"]
        row["sound_ratio"] = row["slow_sound_s"] / row["default_sound_s"]
        rows.append(row)
    write_csv(OUT / "pace.csv", list(rows[0]), rows)
    for code in (*LANGUAGES, None):
        for name in ("ratio", "sound_ratio"):
            r = [row[name] for row in rows if code in (None, row["language"])]
            print(
                code or "all",
                name,
                f"n={len(r)} median {np.median(r):.3f} range {min(r):.3f} to {max(r):.3f}",
            )


# --- The card's verdicts ------------------------------------------------------------------------------


def verdicts(rows: list[dict], condition: str) -> dict[str, tuple[bool, str]]:
    """Each rule of the card that applies to this lever: (passed, what was measured)."""
    mine = [r for r in rows if r["condition"] == condition]
    made = [r for r in mine if r["status"] == "ok"]
    lost = len(mine) - len(made)
    out: dict[str, tuple[bool, str]] = {}
    if condition != "W2":
        errors = [r[f"pause_{k}_ms"] - r[f"target_{k}_ms"] for r in made for k in ("before", "after")
                  if r.get(f"target_{k}_ms") is not None]  # fmt: skip
        s = summary(errors)
        share = s["within50"] * s["n"] / (s["n"] + 2 * lost)
        out["pauses"] = (
            share >= 0.9,
            (
                f"{share:.1%} of {s['n'] + 2 * lost} edges within 50 ms; "
                f"median {s['median']:.1f}, p90 {s['p90']:.1f} ms"
            ),
        )
    if condition in ("W2", "W3"):
        got = [r["stretch"] for r in made]
        good = sum(0.10 <= g <= 0.20 for g in got)
        out["stretch"] = (
            good >= 0.9 * len(mine),
            (
                f"{good} of {len(mine)} clips in 10 to 20 %; median {np.median(got):.1%}, "
                f"range {min(got):.1%} to {max(got):.1%}"
            ),
        )
    kit = [r["line"] for r in made if r["kit_clicks"] > r["kit_clicks_before_clip"]]
    step = [r["line"] for r in made if r["step_clicks"]]
    out["clicks"] = not kit and not step and not lost, f"kit: {kit or 'none'}; steps: {step or 'none'}"
    for name in ("lenient", "strict"):
        heard = [r for r in mine if r.get(f"found_{name}") is not None]
        if len(heard) < len(made):
            out[f"found, {name}"] = False, f"not finished: {len(heard)} of {len(made)} clips heard"
            continue
        now, was = (sum(bool(r.get(k)) for r in mine) for k in (f"found_{name}", f"found_{name}_before"))
        out[f"found, {name}"] = now >= was - 1, f"{now} of {len(mine)}, before {was}"
    return out


def report(rows: list[dict]) -> None:
    for condition in ("W1", "W2", "W3", "S1"):
        if not any(r["condition"] == condition for r in rows):
            continue
        v = verdicts(rows, condition)
        print(f"\n{condition}: {'PASS' if all(ok for ok, _ in v.values()) else 'FAIL'}")
        for name, (ok, text) in v.items():
            print(f"  {'pass' if ok else 'FAIL'}  {name}: {text}")
        mine = [r for r in rows if r["condition"] == condition and r["status"] == "ok"]
        if condition != "W2":
            for k, asked in (("before", BEFORE_MS), ("after", AFTER_MS)):
                has = [r for r in mine if r.get(f"target_{k}_ms") is not None]
                e = summary([r[f"pause_{k}_ms"] - r[f"target_{k}_ms"] for r in has])
                plain = summary([r[f"pause_{k}_ms"] - asked for r in has])
                other = [summary([r[f"pause_{k}_ms_{d}db"] - r[f"target_{k}_ms"] for r in has])["within50"]
                         for d in (30, 40)]  # fmt: skip
                kept = sum(r[f"target_{k}_ms"] > asked for r in has)
                print(f"        {k}: n={e['n']} median {e['median']:.1f} p90 {e['p90']:.1f} within "
                      f"{e['within50']:.0%} (30 dB {other[0]:.0%}, 40 dB {other[1]:.0%}); longer kept at "
                      f"{kept}; against plain {asked} ms: within {plain['within50']:.0%}")  # fmt: skip
        for name in ("outside_match", "value_pitch_st", "step_ratio", "join1_level_db", "join1_pitch_st",
                     "join2_level_db", "join2_pitch_st"):  # fmt: skip
            v = [r[name] for r in mine if isinstance(r.get(name), float) and np.isfinite(r[name])]
            if v:
                print(f"        {name}: n={len(v)} median {np.median(v):.2f} {min(v):.2f}..{max(v):.2f}, "
                      f"median size {np.median(np.abs(v)):.2f}")  # fmt: skip


def context() -> None:
    """Report only, written after the first full measurement: numbers that say how to read the verdicts."""
    from voice_ai.audio import read_wav

    rows = measure_all()
    for condition in ("W1", "W3"):
        moved, idle, open_edges = [], 0, []
        for r in (r for r in rows if r["condition"] == condition and r["status"] == "ok"):
            for k, asked in (("before", BEFORE_MS), ("after", AFTER_MS)):
                original = r.get(f"original_{k}_ms")
                if original is None:
                    continue
                if original >= asked:
                    idle += 1
                    continue
                moved.append(r[f"pause_{k}_ms"] - asked)
                if original == 0:
                    open_edges.append(moved[-1])
        print(condition, "edges already as long as asked:", idle)
        print("  edges the lever had to change:", summary(moved))
        print("  of those, with no silence before:", summary(open_edges))

    anywhere, at_words = [], []
    for u, _ in lines():
        attempt = load(u["id"], "E0")["attempt"]
        x, sr = read_wav(attempt["audio_path"])
        db = levels(x, sr)
        loud = db > np.percentile(db, 95) - DROP_DB
        anywhere += [step_ratio(x, sr, i / 1000) > 1 for i in range(10, len(db) - 10, 10) if loud[i]]
        words = cached_answer("elevenlabs", attempt["request_hashes"][0])["provider_timing"]["words"]
        at_words += [step_ratio(x, sr, w[k]) > 1 for w in words for k in ("start", "end")]
    print(f"untouched E0 clips, step over 1.0: {np.mean(anywhere):.1%} of {len(anywhere)} sounding points,")
    print(f"  {np.mean(at_words):.1%} of {len(at_words)} word edges")

    level, pitch = [], []
    n = 0.2
    for u, _ in lines():
        x, sr = read_wav(load(u["id"], "S0")["attempt"]["audio_path"])
        first, last = sound_bounds(x, sr)
        for a, b in silences(x, sr):
            if b - a < 0.1 or a <= first or b >= last:
                continue
            left, right = x[: round(a * sr)][-round(n * sr) :], x[round(b * sr) :][: round(n * sr)]
            level.append(rms_db(right) - rms_db(left))
            pitch.append(semitones(median_f0(left, sr), median_f0(right, sr)))
    pitch = [p for p in pitch if np.isfinite(p)]
    print(f"S0, across the voice's own pauses of 100 ms or more: level change median size "
          f"{np.median(np.abs(level)):.1f} dB (n={len(level)}), pitch {np.median(np.abs(pitch)):.1f} st "
          f"(n={len(pitch)})")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["warp", "stitch", "hear", "measure", "pace", "report", "context"])
    parser.add_argument("--lines", help="comma-separated line ids; default all 20")
    args = parser.parse_args()
    if args.step == "warp":
        make("elevenlabs", ("W1", "W2", "W3"), args.lines)
    elif args.step == "stitch":
        make("sarvam", ("S1",), args.lines)
    elif args.step == "hear":
        hear_all(args.lines)
    elif args.step == "pace":
        pace_all()
    elif args.step == "context":
        context()
    else:
        rows = measure_all()
        if args.step == "measure":
            write_csv(OUT / "measurements.csv", FIELDS, rows)
        report(rows)


if __name__ == "__main__":
    main()
