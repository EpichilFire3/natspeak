"""Failures and friction of a finished benchmark run: one command, a markdown report and a JSON file.

    uv run --no-sync python scripts/eval_measures.py out/bench/evalset-v4flash-phone \
      --judge out/bench/evalset-v4flash-whisper --judge out/bench/evalset-v4flash-indic

RUN is a folder whose phone line has been scored, by `pkit bench panel` as a rule. `--judge` adds copies of
the same run that one recogniser scored alone, for the line conditions the panel did not hear. Writes
measures.md and measures.json into RUN/report, beside report.md. Reads stored files only: no call, no audio,
no cost. What is measured: docs/eval-plan.md. How: src/voice_ai/analysis/run_measures.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from voice_ai.analysis.run_measures import headline_text, load, measure, to_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path, help="a scored run folder")
    parser.add_argument("--judge", type=Path, action="append", default=[], metavar="FOLDER",
                        help="a copy of the run that one recogniser scored alone; repeat")
    parser.add_argument("--out", type=Path, help="default: RUN/report")
    args = parser.parse_args(argv)
    try:
        result = measure(load(args.run, args.judge))
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = args.out or args.run / "report"
    out.mkdir(parents=True, exist_ok=True)
    (out / "measures.md").write_text(to_markdown(result), "utf-8")
    (out / "measures.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(headline_text(result))
    print(f"wrote {out / 'measures.md'} and {out / 'measures.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
