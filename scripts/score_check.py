"""Score the by-ear check: what a person heard, against what the panel of recognisers heard.

uv run python scripts/score_check.py <results file> [...] [--key <a page's key.json>]

Without --key each file is scored against the by-ear page under site/ it was made on (site/check*/key.json, by
build), one report a page.

Plain text on the screen; nothing is written. "Not sure" counts as not heard and is also shown on its own.
The optional ticks (too fast, pauses, wording, a different value) and notes are counted and listed, never
tested: they say how a value was said, and no claim rests on them. A file made before the ticks existed has
none.
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"
LANGS = {"hi": "Hindi", "mr": "Marathi", "gu": "Gujarati", "en": "English"}
ANSWERS = ("yes", "no", "unsure")
MARKS = {"fast": "too fast", "pauses": "pauses", "wording": "wording", "wrong": "different value"}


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
            answers = [(a["answered_at"], a["trial"], a["answer"], a["replays"],
                        tuple(m for m in MARKS if m in (a.get("marks") or ())),
                        str(a.get("note") or "").strip()) for a in r["answers"]]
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
    for _, trial, answer, replays, marks, note in sorted(found):
        if trial in seen:
            twice += 1
        elif trial not in key["trials"] or answer not in (*ANSWERS, "audio_error"):
            unknown += 1
        elif answer == "audio_error":
            unplayed += 1
        else:
            seen.add(trial)
            rows.append(key["trials"][trial] | {"trial": trial, "answer": answer, "replays": replays,
                                                "heard": int(answer == "yes"), "marks": marks, "note": note})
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


def marks_part(rows: list[dict], key: dict) -> list[str]:
    """The ticks and notes, counted. Nothing if the files hold none: the page had none before 25 Dec 18:00."""
    if not any(r.get("marks") or r.get("note") for r in rows):
        return []
    lines = [["", "clips", "any tick", *MARKS.values(), "with a note"]]
    groups = list(by_language(rows))
    groups += [(arm, [r for r in rows if r["arm"] == arm]) for arm in sorted({r["arm"] for r in rows})]
    groups += [(f"answer: {a}", [r for r in rows if r["answer"] == a]) for a in ANSWERS]
    for name, mine in groups:
        if mine:
            lines.append([name, len(mine), sum(bool(r["marks"]) for r in mine),
                          *(sum(m in r["marks"] for r in mine) for m in MARKS),
                          sum(bool(r["note"]) for r in mine)])
    out = ["", "Ticks: how the value was said, on every clip answered (counts only, no test)", *table(lines)]
    place, count = {}, {}
    for trial, t in key["trials"].items():  # the key lists each language in the order the page plays it
        count[t["lang"]] = count.get(t["lang"], 0) + 1
        place[trial] = count[t["lang"]]
    said = [r for r in rows if r["marks"] or r["note"]]
    out += ["", "Each clip with a tick or a note: language and place on the page, arm, value, answer, ticks,"
            " note"]
    for r in sorted(said, key=lambda r: (list(LANGS).index(r["lang"]), place[r["trial"]])):
        ticks = ", ".join(MARKS[m] for m in r["marks"]) or "no tick"
        what = " ".join(str(r[k]) for k in ("kind", "shown") if r.get(k))
        note = f' | "{r["note"]}"' if r["note"] else ""
        where = f"{LANGS[r['lang']]} {place[r['trial']]}"
        out.append(f"  {where} | {r['arm']} | {what} | {r['answer']} | {ticks}{note}")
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
    return "\n".join(out + marks_part(rows, key))


def by_page(paths: list[Path], site: Path = SITE) -> tuple[list[tuple[Path, dict, list[Path]]], list[str]]:
    """((page folder, its key, the files made on it), notes on the files made on no page here)."""
    keys = {}
    for path in sorted(site.glob("check*/key.json")):
        key = json.loads(path.read_text(encoding="utf-8"))
        keys[key["build"]] = (path.parent, key, [])
    notes = []
    for path in paths:
        try:
            build = json.loads(path.read_text(encoding="utf-8"))["build"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            notes.append(f"{path.name}: not a results file ({type(e).__name__}), left out")
            continue
        if build in keys:
            keys[build][2].append(path)
        else:
            notes.append(f"{path.name}: made on build {build}, which no page under {site.name}/ has. "
                         "Left out")
    return [page for page in keys.values() if page[2]], notes


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--key", type=Path, help="default: the key of each page under site/ a file was made on")
    args = p.parse_args()
    if args.key:
        key = json.loads(args.key.read_text(encoding="utf-8"))
        pages, stray = [(args.key.parent, key, args.files)], []
    else:
        pages, stray = by_page(args.files)
    out, scored = [], 0
    for folder, key, files in pages:
        rows, notes = load(files, key)
        scored += len(rows)
        head = [f"===== {folder.name}: {len(files)} files ====="] if len(pages) > 1 else []
        body = [report(rows, notes, key)] if rows else ["No answers to score.", *notes]
        out.append("\n".join(head + body))
    out += [f"Note: {note}" for note in stray]
    if not scored:
        raise SystemExit("\n".join(out if pages else ["No answers to score.", *out]))
    print("\n\n".join(out))


if __name__ == "__main__":
    main()
