"""One recogniser reads the clips the dictation page plays. A check of the clips, not a result of the pilot.

    export KIT_CACHE_MODE=record KIT_MAX_SPEND_INR=<ledger total + 4>
    uv run --no-sync python scripts/delivery_readback.py

Writes `readback.json` and `readback-key.md` into the pilot folder. Both hold the values: the listener
must not open them before the dictation test. Prints counts only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from natspeak.adapt.recognisers import stt_recogniser
from natspeak.text import entities

ROOT = Path(__file__).resolve().parents[1]


def spans_by_id(data_dir: Path) -> dict[str, dict]:
    rows = {}
    for path in sorted(data_dir.glob("*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pilot", type=Path, default=ROOT / "out/delivery/pilot")
    ap.add_argument("--data", type=Path, default=ROOT / "data/delivery")
    ap.add_argument("--arms", default="played", help="'played' (the arm the page plays) or 'all'")
    args = ap.parse_args()

    manifest = json.loads((args.pilot / "manifest.json").read_text("utf-8"))
    items = spans_by_id(args.data)
    recogniser = stt_recogniser("sarvam")
    rows, cost = [], 0.0
    for line in manifest["lines"]:
        item = items[line["id"]]
        arms = [line["play_arm"]] if args.arms == "played" else list(line["clips"])
        for arm in arms:
            heard = recogniser.transcribe(args.pilot / line["clips"][arm], item["language"])
            cost += heard.cost_inr
            for value, span in zip(line["values"], item["spans"], strict=True):
                if value["kind"] != span["kind"]:
                    raise SystemExit(f"{line['id']}: manifest and data disagree on value {value['index']}")
                found = entities.match(span["kind"], span["value"], heard.text, item["language"])
                rows.append({
                    "id": line["id"], "lang": line["lang"], "arm": arm, "played": arm == line["play_arm"],
                    "index": value["index"], "kind": span["kind"], "value": span["value"],
                    "written": value["written"], "found": found.found, "heard": found.heard, "how": found.how,
                    "sent": line["sent"][arm], "transcript": heard.text,
                })

    out = {"recogniser": recogniser.name, "params": recogniser.params, "strict": False, "rows": rows}
    (args.pilot / "readback.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")

    md = ["# Read-back of the played clips: KEY, holds the values",
          "",
          "**Do not open before you have taken the dictation test.**",
          "",
          f"Recogniser {recogniser.name}, {recogniser.params}. One call a clip. "
          "Flagged = the matcher did not find the value in the transcript.",
          ""]
    for row in rows:
        mark = "found" if row["found"] else "FLAGGED"
        md += [f"## {row['id']} {row['arm']} {row['kind']} {row['written']}: {mark}",
               "",
               f"- sent: {row['sent']!r}",
               f"- heard: {row['transcript']!r}",
               f"- match: {row['how']}, {row['heard']!r}",
               ""]
    (args.pilot / "readback-key.md").write_text("\n".join(md), "utf-8")

    print(f"clips read: {len({(r['id'], r['arm']) for r in rows})}, values: {len(rows)}")
    for arm in sorted({r["arm"] for r in rows}):
        mine = [r for r in rows if r["arm"] == arm]
        flagged = [f"{r['id']}:{r['kind']}" for r in mine if not r["found"]]
        names = ", ".join(flagged) or "none"
        print(f"{arm}: found {len(mine) - len(flagged)} of {len(mine)}; flagged: {names}")
    print(f"list price of these answers: INR {cost:.2f} (answers already in the cache are not billed again)")


if __name__ == "__main__":
    main()
