"""Score the dictation page: what the listener typed, against what the message said.

uv run --no-sync python scripts/score_dictation.py <results file> [...] [--key site/dictate/key.json]

Plain text on the screen; nothing is written. Counts only: out/delivery/CARD.md claims no gain from one
listener, so there are no p-values. Its three-part rule is printed at the end; part 3 is read from the signal
report.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY = ROOT / "site/dictate/key.json"
SIGNAL = ROOT / "out/delivery/pilot/signal.md"
LANGS = {"hi": "Hindi", "mr": "Marathi", "gu": "Gujarati", "en": "English"}
KINDS = ("code", "phone", "amount", "date", "time", "quantity")
PACES = ("too fast", "about right", "too slow")
BASE, OURS = "plain", "delivery"  # the two arms of the card's rule
LONGEST = 1.6  # the card: the median length of `delivery` is at most this many times `plain`

MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
SIZES = {
    r"(lakhs?|lacs?|लाख|લાખ)": 100_000,
    r"(crores?|करोड़|करोड़|कोटी|કરોડ)": 10_000_000,
    r"(thousand|हज़ार|हज़ार|हजार|હજાર)": 1000,
}
RUPEE = r"₹|\brs\b\.?|\binr\b|\brupees?\b|रुपये|रुपए|रूपये|रुपया|रु\.?|રૂપિયા|રૂ\.?|/-"


# ---- typed text to the canonical form of the manifest


def ascii_digits(s: str) -> str:
    """Digits of any script (Devanagari, Gujarati) to 0-9."""
    return "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in s)


def decimal(s: str) -> Decimal | None:
    s = re.sub(r"[\s,]", "", s).rstrip(".")
    try:
        return Decimal(s) if re.fullmatch(r"\d*\.?\d+", s) else None
    except InvalidOperation:
        return None


def code(s: str) -> str:
    return re.sub(r"[\W_]", "", s).upper()


def phone(s: str) -> str:
    return re.sub(r"\D", "", s)


def amount(s: str) -> str:
    s, size = re.sub(RUPEE, " ", s.lower()).strip(), 1
    for word, times in SIZES.items():
        if m := re.fullmatch(rf"(.*?)\s*{word}", s):
            s, size = m[1], times
            break
    n = decimal(s)
    if n is None:
        return ""
    n *= size
    return f"{n:.2f}" if n == round(n, 2) else str(n)


def date(typed: str | dict) -> str:
    """YYYY-MM-DD, with zeros for a part left empty."""
    if isinstance(typed, dict):
        day, month, year = (typed.get(k, "").strip() for k in ("day", "month", "year"))
    elif m := re.fullmatch(r"\s*(\d{4})-(\d{1,2})-(\d{1,2})\s*", typed):
        year, month, day = m.groups()
    elif m := re.fullmatch(r"\s*(\d{1,2})(?:st|nd|rd|th)?[\s/.-]+(\w+)[\s/.,-]*(\d*)\s*", typed):
        day, month, year = m.groups()  # day first, as in India
    else:
        return ""
    if month[:3].lower() in MONTHS:
        month = str(MONTHS.index(month[:3].lower()) + 1)
    if not all(re.fullmatch(r"\d*", x) for x in (day, month, year)):
        return ""
    if len(year) == 2:
        year = "20" + year
    return f"{int(year or 0):04d}-{int(month or 0):02d}-{int(day or 0):02d}"


def time(typed: str | dict) -> str:
    """HH:MM on the 24-hour clock. With no AM or PM the hour is taken as typed. No minutes is :00."""
    if isinstance(typed, dict):
        hour, minute, half = (typed.get(k, "").strip() for k in ("hour", "minute", "half"))
    else:
        clock = r"\s*(\d{1,2})(?:\s*[:.]\s*(\d{1,2}))?\s*(?:([ap])\.?\s*m\.?)?\s*"
        m = re.fullmatch(clock, typed, re.IGNORECASE)
        if not m:
            return ""
        hour, minute, half = m[1], m[2] or "", (m[3] + "M") if m[3] else ""
    if not re.fullmatch(r"\d{1,2}", hour) or not re.fullmatch(r"\d{0,2}", minute):
        return ""
    h, half = int(hour), half.upper()
    if half and h <= 12:
        h = h % 12 + (12 if half == "PM" else 0)
    return f"{h:02d}:{int(minute or 0):02d}"


def quantity(s: str) -> str:
    """The number, without its unit. 4½ is 4.5, and 4:30 (hours and minutes) is 4.5."""
    for sign, part in (("½", ".5"), ("¼", ".25"), ("¾", ".75")):
        s = re.sub(rf"\s*{sign}", part, s)
    if m := re.match(r"\s*(\d+):(\d{2})\b", s):
        return f"{(Decimal(m[1]) + Decimal(m[2]) / 60).normalize():f}"
    m = re.match(r"\s*([\d,]*\.?\d+)", s)
    n = decimal(m[1]) if m else None
    return "" if n is None else f"{n.normalize():f}"


READ = {"code": code, "phone": phone, "amount": amount, "date": date, "time": time, "quantity": quantity}


def normal(kind: str, typed: str | dict) -> str:
    """The canonical form of what was typed; empty if it cannot be read as that kind."""
    if isinstance(typed, dict):
        typed = {k: ascii_digits(v) for k, v in typed.items()}
    else:
        typed = ascii_digits(typed)
        if not typed.strip():
            return ""
    return READ[kind](typed)


def right(kind: str, typed: str | dict, answer: str) -> bool:
    got = normal(kind, typed)
    if not got:
        return False
    if kind == "phone" and len(answer) == 10:  # +91 or 0 before a ten-digit number is not a mistake
        return got in (answer, "91" + answer, "0" + answer)
    if kind == "quantity":
        return Decimal(got) == Decimal(answer)
    if kind == "date":  # a part the message did not say (zeros in the answer) is not asked for
        parts = zip(got.split("-"), answer.split("-"), strict=True)
        return all(a == b or not int(b) for a, b in parts)
    return got == answer


def as_typed(typed: str | dict) -> str:
    if isinstance(typed, dict):
        typed = " ".join(f"{k} {v}" for k, v in typed.items() if v.strip())
    return typed.strip() or "(empty)"


# ---- the results files


def load(paths: list[Path], key: dict) -> tuple[list[dict], list[str]]:
    """(answered clips, notes). Of several files from one sitting the fullest counts, the latest if equal.
    Across sittings a clip counts once: the earliest answer to it."""
    notes, sittings = [], {}
    for path in paths:
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
            if r["format"] != "dictation/1":
                raise ValueError
            answers, session = r["answers"], r["session"]
            last = max((a["answered_at"] for a in answers), default="")
            this = (len(answers), last, path.name, r["planned"], answers)
            build = r["build"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            notes.append(f"{path.name}: not a dictation results file ({type(e).__name__}), left out")
            continue
        if build != key["build"]:
            notes.append(f"{path.name}: made on build {build}, the key is build {key['build']}. Left out")
            continue
        before = sittings.get(session)
        if before:
            notes.append(f"{path.name}: same sitting as {before[2]}, the fuller file is used")
        if not before or this[:2] > before[:2]:
            sittings[session] = this
    notes += [f"{name}: {n} of {planned} clips answered" for n, _, name, planned, _ in sittings.values()
              if n < planned]
    clips, seen, twice, unknown = [], set(), 0, 0
    found = [a for *_, answers in sittings.values() for a in answers]
    for a in sorted(found, key=lambda a: (a["answered_at"], a["trial"])):
        trial = key["trials"].get(a["trial"])
        if a["trial"] in seen:
            twice += 1
        elif not trial or len(a["fields"]) != len(trial["values"]):
            unknown += 1
        elif a["status"] == "audio_error":
            notes.append(f"{trial['line']} ({trial['arm']}): did not play, left out")
        else:
            seen.add(a["trial"])
            clips.append(trial | {k: a[k] for k in ("replays", "pace", "person", "note")} | {
                "values": [judge(v, f) for v, f in zip(trial["values"], a["fields"], strict=True)]})
    for n, what in ((twice, "repeated answers to a clip already answered, left out"),
                    (unknown, "answers not in the key, left out")):
        if n:
            notes.append(f"{n} {what}")
    return clips, notes


def judge(value: dict, field: dict) -> dict:
    kind, answer = value["kind"], value["answer"]
    return value | field | {
        "right_first": not field["first_missed"] and right(kind, field["first"], answer),
        "right_end": not field["missed"] and right(kind, field["final"], answer),
    }


# ---- the report


def table(lines: list[list]) -> list[str]:
    widths = [max(len(str(line[i])) for line in lines) for i in range(len(lines[0]))]
    return ["  " + "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w)
                             for i, (c, w) in enumerate(zip(line, widths, strict=True))) for line in lines]


HEAD = ["", "clips", "values", "typed at first play", "RIGHT AT FIRST PLAY", "right in the end",
        "could not catch", "clips replayed", *PACES, "person: yes", "person: no"]


def counts(clips: list[dict], kind: str | None = None) -> list[int]:
    """One row under HEAD. With a kind: its values, and the marks of the clips that hold one."""
    if kind:
        clips = [c for c in clips if any(v["kind"] == kind for v in c["values"])]
    values = [v for c in clips for v in c["values"] if kind in (None, v["kind"])]
    return [len(clips), len(values), sum(v["first_filled"] and not v["first_missed"] for v in values),
            sum(v["right_first"] for v in values), sum(v["right_end"] for v in values),
            sum(v["missed"] for v in values), sum(c["replays"] > 0 for c in clips),
            *(sum(c["pace"] == pace for c in clips) for pace in PACES),
            *(sum(c["person"] == mark for c in clips) for mark in ("yes", "no"))]


def length_part(signal: Path) -> tuple[bool | None, str]:
    """Part 3 of the rule, from the report's line "Median length of `delivery` against `plain`: N times"."""
    if not signal.is_file():
        return None, f"not available ({signal} is not there)"
    found = set()
    for line in signal.read_text(encoding="utf-8").splitlines():
        low = line.lower()
        if "median length" in low and OURS in low and BASE in low and "at most" not in low:
            found.update(re.findall(r"(\d+(?:\.\d+)?)\s*(?:times|x\b|×)", low))
    if len(found) != 1:
        return None, (f"not available ({signal} has no single line like "
                      f"\"Median length of {OURS} against {BASE}: 1.23 times\"; read it by eye)")
    ratio = float(found.pop())
    return ratio <= LONGEST, f"{ratio:g} times"


def rule(clips: list[dict], key: dict, signal: Path) -> list[str]:
    mine = {arm: [c for c in clips if c["arm"] == arm] for arm in (BASE, OURS)}
    first, fast, asked = ({arm: f(cs) for arm, cs in mine.items()} for f in (
        lambda cs: sum(v["right_first"] for c in cs for v in c["values"]),
        lambda cs: sum(c["pace"] == "too fast" for c in cs),
        lambda cs: sum(len(c["values"]) for c in cs)))
    longer, said = length_part(signal)
    parts = [
        (first[OURS] > first[BASE], f"1. {OURS} has more values typed right after the first play than {BASE}",
         f"{OURS} {first[OURS]} of {asked[OURS]}, {BASE} {first[BASE]} of {asked[BASE]}"),
        (fast[OURS] < fast[BASE], f"2. {OURS} has fewer \"too fast\" marks than {BASE}",
         f"{OURS} {fast[OURS]} of {len(mine[OURS])}, {BASE} {fast[BASE]} of {len(mine[BASE])}"),
        (longer, f"3. The median length of {OURS} is at most {LONGEST} times {BASE}", said),
    ]
    out = ["", "The card's rule: a larger run follows only if all three hold"]
    for held, what, numbers in parts:
        out.append(f"  {what}: {numbers}" + ("" if held is None else ". HELD" if held else ". NOT HELD"))
    failed = [what[0] for held, what, _ in parts if held is False]
    left = len(key["trials"]) - len(clips)
    if left:
        out.append(f"  Not final: {left} of {len(key['trials'])} clips have no answer.")
    if failed:
        out.append(f"  Result{' so far' if left else ''}: part {' and '.join(failed)} not held. Stop.")
    elif longer is None:
        out.append("  Result: open until part 3 is known.")
    else:
        out.append(f"  Result{' so far' if left else ''}: all three held.")
    return out


def report(clips: list[dict], notes: list[str], key: dict, signal: Path = SIGNAL) -> str:
    arms = list(dict.fromkeys([BASE, OURS, *sorted({t["arm"] for t in key["trials"].values()})]))
    by_arm = {arm: [c for c in clips if c["arm"] == arm] for arm in arms}
    out = [f"Dictation, run {key['run']}, build {key['build']}: {len(clips)} of {len(key['trials'])} clips "
           f"answered, {sum(len(c['values']) for c in clips)} values. Counts only: no gain is claimed."]
    out += [f"Note: {note}" for note in notes]
    out += ["", "By arm", *table([HEAD, *([arm, *counts(cs)] for arm, cs in by_arm.items())])]
    out += ["", "By kind (a clip that asks two kinds is in both, with its marks)"]
    out += table([HEAD, *([f"{kind}, {arm}", *counts(cs, kind)] for kind in KINDS
                          if any(v["kind"] == kind for c in clips for v in c["values"])
                          for arm, cs in by_arm.items())])
    out += ["", "By language"]
    out += table([HEAD, *([f"{name}, {arm}", *counts([c for c in cs if c["lang"] == lang])]
                          for lang, name in LANGS.items() if any(c["lang"] == lang for c in clips)
                          for arm, cs in by_arm.items())])

    out += ["", "Every value not right after the first play"]
    wrong = [[c["line"], c["arm"], v["kind"],
              *(f"{as_typed(v[typed])}{' [could not catch]' if v[missed] else ''}"
                for typed, missed in (("first", "first_missed"), ("final", "missed"))),
              v["answer"], "yes" if v["right_end"] else "no"]
             for c in sorted(clips, key=lambda c: c["line"]) for v in c["values"]
             if not (v["right_first"] and v["right_end"])]
    head = ["line", "arm", "kind", "typed at first play", "typed in the end", "expected", "right in the end"]
    out += table([head, *wrong]) if wrong else ["  none"]
    out += ["", "Notes, as written"]
    out += [f"  {c['line']} ({c['arm']}): {c['note']}" for c in sorted(clips, key=lambda c: c["line"])
            if c["note"]] or ["  none"]
    return "\n".join(out + rule(clips, key, signal))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--key", type=Path, default=KEY)
    p.add_argument("--signal", type=Path, default=SIGNAL, help="the signal report, for part 3 of the rule")
    args = p.parse_args()
    if not args.key.is_file():
        raise SystemExit(f"{args.key}: not there. Build the page first (scripts/build_dictation.py)")
    key = json.loads(args.key.read_text(encoding="utf-8"))
    clips, notes = load(args.files, key)
    if not clips:
        raise SystemExit("\n".join(["No answers to score.", *notes]))
    print(report(clips, notes, key, args.signal))


if __name__ == "__main__":
    main()
