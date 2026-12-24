"""Score the by-ear check: what a person heard, against what the panel of recognisers heard.

uv run python scripts/score_check.py <results file> [...]

Plain text on the screen; nothing is written. "Not sure" counts as not heard and is also shown on its own.
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

KEY = Path(__file__).resolve().parents[1] / "site/check/key.json"
LANGS = {"hi": "Hindi", "mr": "Marathi", "gu": "Gujarati", "en": "English"}
ANSWERS = ("yes", "no", "unsure")


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided p for b against c discordant pairs."""
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def load(paths: list[Path], key: dict) -> tuple[list[dict], list[str]]:
    """(answered trials, notes). Of several files from one sitting the fullest counts, the latest if equal.
    Across sittings a clip counts once: the earliest answer to it."""
    notes, sittings = [], {}
    for path in paths:
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
            answers = [(a["answered_at"], a["trial"], a["answer"], a["replays"]) for a in r["answers"]]
            build, planned, session = r["build"], r["planned"], r["session"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            notes.append(f"{path.name}: not a results file ({type(e).__name__}), left out")
            continue
        if build != key["build"]:
            notes.append(f"{path.name}: made on build {build}, the key is build {key['build']}. Left out")
            continue
        before = sittings.get(session)
        if before:
            notes.append(f"{path.name}: same sitting as {before[2]}, the fuller file is used")
        this = (len(answers), max(answers, default=("",))[0], path.name, planned, answers)
        if not before or this[:2] > before[:2]:
            sittings[session] = this
    notes += [f"{name}: {n} of {planned} clips answered" for n, _, name, planned, _ in sittings.values()
              if n < planned]
    found = [a for *_, answers in sittings.values() for a in answers]
    rows, seen, twice, unplayed, unknown = [], set(), 0, 0, 0
    for _, trial, answer, replays in sorted(found):
        if trial in seen:
            twice += 1
        elif trial not in key["trials"] or answer not in (*ANSWERS, "audio_error"):
            unknown += 1
        elif answer == "audio_error":
            unplayed += 1
        else:
            seen.add(trial)
            rows.append(key["trials"][trial] | {"trial": trial, "answer": answer, "replays": replays,
                                                "heard": int(answer == "yes")})
    for n, what in ((twice, "repeated answers to a clip already answered, left out"),
                    (unplayed, "clips did not play, left out"),
                    (unknown, "answers not in the key, left out")):
        if n:
            notes.append(f"{n} {what}")
    return rows, notes


def pairs(rows: list[dict], claim: str, arms: list[str]) -> tuple[list[tuple[dict, dict]], int]:
    """(the values of a claim with both arms answered, how many have only one)."""
    values: dict[str, dict] = {}
    for r in rows:
        if claim in r["sets"]:
            values.setdefault(r["value"], {})[r["arm"]] = r
    whole = [(v[arms[0]], v[arms[1]]) for v in values.values() if len(v) == 2]
    return whole, len(values) - len(whole)


def table(lines: list[list]) -> list[str]:
    widths = [max(len(str(line[i])) for line in lines) for i in range(len(lines[0]))]
    return ["  " + "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w)
                             for i, (c, w) in enumerate(zip(line, widths, strict=True))) for line in lines]


def by_language(rows: list[dict], lang=lambda r: r["lang"]):
    for code, name in LANGS.items():
        mine = [r for r in rows if lang(r) == code]
        if mine:
            yield name, mine
    yield "All", rows


def claim_part(rows: list[dict], claim: str, arms: list[str]) -> list[str]:
    first, second = arms
    out = ["", f"Claim {claim}: {first} against {second}, values where the panel heard only one of them"]
    whole, half = pairs(rows, claim, arms)
    if half:
        out.append(f"  {half} values have an answer for one arm only and are left out")
    if not whole:
        return [*out, "  no answers"]
    lines = [["", "values", f"heard {first}", f"heard {second}", "both", f"only {first}", f"only {second}",
              "neither", "p", f"not sure {first}", f"not sure {second}", f"panel: only {first}",
              f"panel: only {second}"]]
    for name, mine in by_language(whole, lambda pair: pair[0]["lang"]):
        n = [(a["heard"], b["heard"]) for a, b in mine]
        only = n.count((1, 0)), n.count((0, 1))
        lines.append([name, len(n), sum(a for a, _ in n), sum(b for _, b in n), n.count((1, 1)), *only,
                      n.count((0, 0)), f"{mcnemar(*only):.3f}", sum(a["answer"] == "unsure" for a, _ in mine),
                      sum(b["answer"] == "unsure" for _, b in mine), sum(a["panel_heard"] for a, _ in mine),
                      sum(b["panel_heard"] for _, b in mine)])
    return [*out, *table(lines)]


def agreement(rows: list[dict]) -> list[str]:
    lines = [["", "clips", "agree", "both heard", "both not", "panel missed, person heard",
              "panel heard, person did not", "of which not sure"]]
    groups = list(by_language(rows))
    groups += [(arm, [r for r in rows if r["arm"] == arm]) for arm in sorted({r["arm"] for r in rows})]
    for name, mine in groups:
        n = [(r["panel_heard"], r["heard"]) for r in mine]
        same = n.count((1, 1)) + n.count((0, 0))
        unsure = sum(r["panel_heard"] and r["answer"] == "unsure" for r in mine)
        lines.append([name, len(n), f"{same} ({100 * same / len(n):.0f}%)", n.count((1, 1)), n.count((0, 0)),
                      n.count((0, 1)), n.count((1, 0)), unsure])
    return ["", "Person against panel, clip by clip, on every clip answered", *table(lines)]


def calibration(rows: list[dict]) -> list[str]:
    out = ["", "Calibration: values where the panel gave adaptive and level0 the same verdict, one clip each"]
    for name, label in (("both_heard", "panel heard both"), ("both_missed", "panel missed both")):
        cell = [r for r in rows if name in r["sets"]]
        lines = [[label, "clips", "person heard", "not heard", "of which not sure"]]
        for lang, mine in by_language(cell):
            yes = sum(r["heard"] for r in mine)
            lines.append([lang, len(mine), yes, len(mine) - yes, sum(r["answer"] == "unsure" for r in mine)])
        out += table(lines)
    return out


def report(rows: list[dict], notes: list[str], key: dict) -> str:
    n = {a: sum(r["answer"] == a for r in rows) for a in ANSWERS}
    again = sum(r["replays"] > 0 for r in rows)
    out = [f"By-ear check, build {key['build']}: {len(rows)} of {len(key['trials'])} clips answered. "
           f"Yes {n['yes']}, no {n['no']}, not sure {n['unsure']}. Played again: {again}."]
    out += [f"Note: {note}" for note in notes]
    for claim, arms in key["claims"].items():
        out += claim_part(rows, claim, arms)
    out += agreement(rows) + calibration(rows)
    out += ["", "p: exact two-sided McNemar on the person's own answers.",
            "The claim tables hold only values where the panel's verdicts differed. They say whether those",
            "verdicts hold up, not how often either arm is heard over the whole benchmark.",
            "The clips were picked by verdict, so the agreement rate is for these clips only."]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--key", type=Path, default=KEY)
    args = p.parse_args()
    key = json.loads(args.key.read_text(encoding="utf-8"))
    rows, notes = load(args.files, key)
    if not rows:
        raise SystemExit("\n".join(["No answers to score.", *notes]))
    print(report(rows, notes, key))


if __name__ == "__main__":
    main()
