"""Can the recogniser panel stand in for a person's ear? Joins the listener's answers to the stored verdicts.

    uv run --no-sync python scripts/panel_vs_ear.py

A look back at the pilot. The listening was casual, so nothing here is counted in the new evaluation, used to
calibrate it or used as a gate (docs/eval-plan.md).

Free and offline: it reads answer files, page keys and run folders, calls nothing and writes nothing. For use
inside the repo only: the listener's own numbers are not for the public site.

"Ear yes" is the answer yes; "not sure" counts as no, as in score_check.py. "Panel yes" is the strict verdict
of the run: at least two of three recognisers found the value. Intervals are 95 % Wilson, from 10 clips up.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from math import sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_check  # noqa: E402
import score_dictation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGES = {"check": "test-sarvam", "check-eleven-v3": "test-eleven-v3"}  # by-ear page -> run folder
JUDGES = ("whisper", "indic", "gemini", "voxtral")
LANG = {"hi": "hi-IN", "mr": "mr-IN", "gu": "gu-IN", "en": "en-IN"}
KINDS = ("amount", "date", "time", "phone", "code", "quantity", "name", "address")
CLIP = ("utterance_id", "provider", "model", "voice", "condition", "channel")  # what a clip id is made of
MIN_N = 10  # below this a share is printed as a count only
DRAWS = 4000


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson interval of k in n, as shares."""
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    middle, half = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (middle - half) / d), min(1.0, (middle + half) / d)


def kappa(both: int, neither: int, panel_only: int, ear_only: int) -> float | None:
    """Cohen's kappa: agreement beyond what the two rates alone would give. None where a rate is 0 or 1."""
    n = both + neither + panel_only + ear_only
    if not n:
        return None
    panel, ear = (both + panel_only) / n, (both + ear_only) / n
    chance = panel * ear + (1 - panel) * (1 - ear)
    return None if chance == 1 else ((both + neither) / n - chance) / (1 - chance)


def share(k: int, n: int) -> str:
    if n < MIN_N:
        return f"{k} of {n}"
    low, high = wilson(k, n)
    return f"{k} of {n}, {100 * k / n:.0f}% ({100 * low:.0f} to {100 * high:.0f})"


def cells(rows: Iterable[dict]) -> tuple[int, int, int, int]:
    """(both yes, both no, panel yes and ear no, panel no and ear yes)."""
    c = Counter((bool(r["panel"]), bool(r["ear"])) for r in rows)
    return c[True, True], c[False, False], c[True, False], c[False, True]


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def verdicts(folder: Path) -> dict[tuple[str, int], bool]:
    """(clip id, span index) -> found, on the phone channel."""
    out = {}
    for r in read_jsonl(folder / "rows.jsonl"):
        if r["channel"] == "phone" and r["correct"] is not None:
            clip = "|".join(r[k] for k in CLIP)
            out[clip, r["span_index"]] = bool(r["correct"])
    return out


def by_ear(page: str, run: str) -> tuple[list[dict], list[str]]:
    """The page's answered clips, each with the run's own panel verdict and how many recognisers heard it."""
    key = json.loads((ROOT / "site" / page / "key.json").read_text(encoding="utf-8"))
    answers, notes = score_check.load(sorted((ROOT / "site" / page / "results").glob("*.json")), key)
    panel = verdicts(ROOT / "out/bench" / run)
    judges = {j: verdicts(ROOT / "out/bench" / f"{run}-{j}") for j in JUDGES}
    rows, unjoined, differs = [], 0, 0
    for a in answers:
        at = (a["clip_id"], a["span_index"])
        if at not in panel:
            unjoined += 1
            continue
        differs += panel[at] != bool(a["panel_heard"])
        said = {j: v[at] for j, v in judges.items() if at in v}
        rows.append(a | {"panel": panel[at], "ear": a["heard"], "votes": sum(said.values()), "judges": said})
    notes.append(f"{len(rows)} of {len(key['trials'])} clips joined; {unjoined} answers with no verdict; "
                 f"{differs} verdicts differ from the page's key")
    return rows, notes


def breakdown(rows: list[dict], groups: list[tuple[str, list[dict]]]) -> list[str]:
    lines = [["", "n", "both yes", "both no", "panel yes, ear no", "panel no, ear yes", "agree"]]
    for name, mine in [*groups, ("all", rows)]:
        if mine:
            yes, no, over, under = cells(mine)
            lines.append([name, len(mine), yes, no, over, under, share(yes + no, len(mine))])
    return score_check.table(lines)


def given_panel(rows: list[dict]) -> list[str]:
    yes, no, over, under = cells(rows)
    k = kappa(yes, no, over, under)
    return [f"  Panel yes: ear yes {share(yes, yes + over)}. Panel no: ear yes {share(under, no + under)}. "
            f"Kappa {'none' if k is None else f'{k:.2f}'}."]


def strata(run: str) -> dict[str, int]:
    """How many values of the whole run fall in each cell of adaptive against as written."""
    found: dict[tuple, dict[str, bool]] = defaultdict(dict)
    for (clip, span), heard in verdicts(ROOT / "out/bench" / run).items():
        *who, arm, _ = clip.split("|")
        found[(*who, span)][arm] = heard
    names = {(1, 1): "both_heard", (0, 0): "both_missed", (1, 0): "adaptive_only", (0, 1): "level0_only"}
    return Counter(names[int(v["adaptive"]), int(v["level0"])] for v in found.values()
                   if {"adaptive", "level0"} <= v.keys())


def whole_run(rows: list[dict], run: str) -> list[str]:
    """The clips were picked where verdicts differ. Weighted back to the run: what the ear would have scored.

    Values where the arms differ were all asked, so they are counted. The rest rest on a few clips a cell, all
    languages together, so they are drawn from a beta (Jeffreys) for the interval.
    """
    size = strata(run)
    total = sum(size.values())
    rng = random.Random(20261228)
    drawn: dict[str, list[float]] = {}
    out = []
    for arm in ("level0", "adaptive"):
        mine = [r for r in rows if r["arm"] == arm]
        known = sum(r["ear"] for r in mine if "B" in r["sets"])
        point, asked, tally = known, [], []
        for cell in ("both_heard", "both_missed"):
            got = [r["ear"] for r in mine if cell in r["sets"]]
            asked.append((size[cell], sum(got), len(got)))
            point += size[cell] * (sum(got) / len(got) if got else 0.5)
            tally.append(f"{cell.replace('_', ' ')} {sum(got)} of {len(got)}, standing for {size[cell]}")
        drawn[arm] = [known + sum(n * rng.betavariate(k + 0.5, m - k + 0.5) for n, k, m in asked)
                      for _ in range(DRAWS)]
        low, high = sorted(drawn[arm])[DRAWS // 40], sorted(drawn[arm])[-DRAWS // 40]
        panel = size["both_heard"] + size[f"{arm}_only"]
        out.append(f"  {arm}: panel {100 * panel / total:.0f}%, ear about {100 * point / total:.0f}% "
                   f"({100 * low / total:.0f} to {100 * high / total:.0f}) of {total} values. "
                   f"Asked: {'; '.join(tally)}")
    return out


def direction(rows: list[dict]) -> str:
    """The values where the panel heard one arm only: which arm the ear heard."""
    whole, _ = score_check.pairs(rows, "B", ["adaptive", "level0"])
    panel = Counter((a["panel"], b["panel"]) for a, b in whole)
    ear = Counter((bool(a["ear"]), bool(b["ear"])) for a, b in whole)
    p = score_check.mcnemar(ear[True, False], ear[False, True])
    return (f"  {len(whole)} values where the panel heard one arm only. "
            f"Panel: rewritten only {panel[True, False]}, as written only {panel[False, True]}. "
            f"Ear: {ear[True, False]} and {ear[False, True]} "
            f"(exact p {p:.2g}), both {ear[True, True]}, neither {ear[False, False]}")


def page_report(page: str, run: str) -> list[str]:
    rows, notes = by_ear(page, run)
    vendor = " ".join(rows[0]["clip_id"].split("|")[1:3])
    unsure = sum(r["answer"] == "unsure" for r in rows)
    out = ["", f"== {vendor}, by ear, value in sight (site/{page}, {run})", *(f"  Note: {n}" for n in notes),
           f"  {unsure} answers were 'not sure' and count as ear no", "", " By language",
           *breakdown(rows, [(LANG[code], [r for r in rows if r["lang"] == code]) for code in LANG]), "",
           " By kind", *breakdown(rows, [(k, [r for r in rows if r["kind"] == k]) for k in KINDS]), "",
           " By version", *breakdown(rows, [(a, [r for r in rows if r["arm"] == a])
                                            for a in ("level0", "adaptive", "redraw")]), "",
           *given_panel(rows)]
    if page == "check":
        rest = [r for r in rows if r["kind"] != "quantity"]
        yes, no, over, under = cells(rest)
        out.append("  Without quantities (the page's label was unclear there): "
                   f"agree {share(yes + no, len(rest))}")
    out += ["", " Ear yes, by how many recognisers found the value"]
    for votes in range(4):
        mine = [r for r in rows if r["votes"] == votes]
        if mine:
            out.append(f"  {votes}: {share(sum(r['ear'] for r in mine), len(mine))}")
    out += ["", " Each recogniser alone against the ear"]
    for j in JUDGES:
        mine = [r | {"panel": r["judges"][j]} for r in rows if j in r["judges"]]
        if mine:
            yes, no, over, under = cells(mine)
            out.append(f"  {j}: agree {share(yes + no, len(mine))}; found but ear no {over}, "
                       f"missed but ear yes {under}")
    return [*out, "", " The difference between the versions", direction(rows), "",
            " Weighted back to the whole run (estimate)", *whole_run(rows, run)]


def dictation() -> list[str]:
    """Typed values against one recogniser. No panel ever read these clips."""
    key = json.loads(score_dictation.KEY.read_text(encoding="utf-8"))
    back = json.loads((ROOT / "out/delivery/pilot/readback.json").read_text(encoding="utf-8"))
    found = {(r["id"], r["arm"], r["index"]): r["found"] for r in back["rows"] if r["played"]}
    rows = {"right after the first play": [], "right in the end": []}
    for path in sorted((ROOT / "site/dictate/results").glob("*.json")):
        answers = json.loads(path.read_text(encoding="utf-8"))
        if answers["build"] != key["build"]:
            continue
        for a in answers["answers"]:
            t = key["trials"][a["trial"]]
            for value, field in zip(t["values"], a["fields"], strict=True):
                at = (t["line"], t["arm"], value["index"])
                if a["status"] != "answered" or at not in found:
                    continue
                for name, typed in (("right after the first play", field["first"]),
                                    ("right in the end", field["final"])):
                    ok = score_dictation.right(value["kind"], typed or "", value["answer"])
                    rows[name].append({"panel": found[at], "ear": ok})
    out = ["", f"== {key['provider']} {key['model']}, dictation, value hidden (site/dictate)",
           f"  Not the panel: one recogniser ({back['recogniser']}), default matcher"]
    return out + [""] + breakdown(rows["right in the end"], list(rows.items()))[:-1]


def wording() -> list[str]:
    """The natural-speech clips against one recogniser's transcript, where it is the clip that was heard."""
    from voice_ai.text.entities import find_entities, match

    key = json.loads((ROOT / "site/wording/key.json").read_text(encoding="utf-8"))
    answers, _ = score_check.load(sorted((ROOT / "site/wording/results").glob("*.json")),
                                  key | {"trials": {k: t | {"sets": [], "arm": "v3"}
                                                    for k, t in key["trials"].items()}})
    pairs = json.loads((ROOT / "out/github-page/pairs.json").read_text(encoding="utf-8"))
    after = {p["id"]: p["after"] for p in pairs["pairs"] if "after" in p}
    rows, changed = [], 0
    for a in answers:
        clip = after.get(a["line"])
        if clip is None or clip["text"] != a["sent"]:
            changed += 1  # the clip was made again since, with other words
            continue
        language = LANG[a["lang"]]
        value = next((e.value for e in find_entities(a["shown"], language) if e.kind == a["kind"]), None)
        if value is None:
            value = next((e.value for e in find_entities(a["text"], language) if e.kind == a["kind"]), None)
        if value is None:
            changed += 1
            continue
        heard = match(a["kind"], value, clip["read_back"], language, strict=True).found
        rows.append({"panel": heard, "ear": a["heard"], "line": a["line"]})
    missed = ", ".join(r["line"] for r in rows if not r["panel"]) or "none"
    return ["", f"== {key['provider']} {key['model']}, natural speech, by ear on clean audio (site/wording)",
            f"  Not the panel: one recogniser ({pairs['recogniser']}), strict matcher. {len(rows)} of "
            f"{len(answers)} clips joined; {changed} left out (the clip was made again since)", "",
            *breakdown(rows, []), f"  Missed by the recogniser: {missed}"]


def not_joined() -> list[str]:
    taken = len(list((ROOT / "site/listen/results").glob("*.json")))
    return ["", "== Not joined to the panel",
            "  Dictation (36 values) and the natural-speech check (32 clips): no panel read those clips.",
            "  One recogniser did, so they are shown above against that one only.",
            f"  The old listening test (site/listen): {taken} answer files. It was never taken.",
            "  bulbul:v4-flash and eleven_v4 on the benchmark lines: the panel read them, nobody heard them."]


def main() -> None:
    out = ["The recogniser panel against one listener, clip by clip. Measured, one listener.",
           "Most by-ear clips were picked because the panel's verdicts differed, so the raw agreement is for",
           "these clips and not for a run; the weighted lines correct for that."]
    for page, run in PAGES.items():
        out += page_report(page, run)
    print("\n".join([*out, *dictation(), *wording(), *not_joined()]))


if __name__ == "__main__":
    main()
