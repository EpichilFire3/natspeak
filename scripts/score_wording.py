"""Read the answers given on the wording page (site/wording/). Counts and a list, no test and no claim.

    uv run --no-sync python scripts/score_wording.py ~/Downloads/by-ear-check-*.json

Plain text on the screen; nothing is written. Files made on another page or build are left out and named. Of
several files of one sitting the fullest counts, as in score_check.py, whose reader is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_check import ANSWERS, LANGS, MARKS, load, table  # noqa: E402

KEY = Path(__file__).resolve().parents[1] / "site/wording/key.json"
SAID = {"yes": "yes", "no": "no", "unsure": "not sure"}


def counts(name: str, groups: list[tuple[str, list[dict]]]) -> list[str]:
    lines = [[name, "clips", *SAID.values(), *MARKS.values(), "with a note"]]
    for label, mine in groups:
        if mine:
            lines.append([label, len(mine), *(sum(r["answer"] == a for r in mine) for a in ANSWERS),
                          *(sum(m in r["marks"] for r in mine) for m in MARKS),
                          sum(bool(r["note"]) for r in mine)])
    return ["", *table(lines)]


def report(rows: list[dict], notes: list[str], key: dict) -> str:
    answered = {r["trial"]: r for r in rows}
    kinds = list(dict.fromkeys(t["kind"] for t in key["trials"].values()))
    out = [f"Wording check, build {key['build']}: {len(rows)} of {len(key['trials'])} clips answered."]
    out += [f"Note: {note}" for note in notes]
    out += counts("By kind", [(k, [r for r in rows if r["kind"] == k]) for k in kinds] + [("all", rows)])
    out += counts("By language", [(name, [r for r in rows if r["lang"] == code])
                                  for code, name in LANGS.items()])
    out += ["", "Every clip, in the order of the page"]
    place: dict[str, int] = {}
    for tid, t in key["trials"].items():  # the key lists each language in the order the page plays it
        place[t["lang"]] = place.get(t["lang"], 0) + 1
        out += ["", f"{LANGS[t['lang']]} {place[t['lang']]} | {t['line']} | {t['kind']} | {t['shown']}",
                f"  written: {t['text']}", f"  sent:    {t['sent']}"]
        r = answered.get(tid)
        if r is None:
            out.append("  answer:  none")
            continue
        ticks = ", ".join(MARKS[m] for m in r["marks"]) or "no tick"
        note = f" | note: {r['note']}" if r["note"] else ""
        out.append(f"  answer:  {SAID[r['answer']]} | {ticks}{note}")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--key", type=Path, default=KEY)
    args = p.parse_args()
    key = json.loads(args.key.read_text(encoding="utf-8"))
    rows, notes = load(args.files, key)
    if not rows:
        raise SystemExit("\n".join(["No answers to read.", *(f"Note: {n}" for n in notes)]))
    print(report(rows, notes, key))


if __name__ == "__main__":
    main()
