"""Read the saved files of one benchmark run: what `natspeak bench report` left in its folder."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

CHANNELS = ("phone", "phone_noisy", "wideband")  # the first one a run has is its main channel


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def md_section(path: Path, heading: str) -> list[str]:
    """The lines under the heading that starts with `heading`, up to the next one. Empty if there is none."""
    if not path.exists():
        return []
    lines = path.read_text("utf-8").splitlines()
    starts = [i for i, x in enumerate(lines) if re.match(r"#+ ", x) and x.lstrip("# ").startswith(heading)]
    if not starts:
        return []
    rest = lines[starts[0] + 1:]
    return rest[:next((i for i, x in enumerate(rest) if re.match(r"#+ ", x)), len(rest))]


def md_tables(path: Path, heading: str) -> list[list[list[str]]]:
    """The tables under the heading that starts with `heading`, as rows of cells, header first."""
    lines = md_section(path, heading)
    if not lines:
        raise SystemExit(f"{path} has no heading that starts with {heading!r}")
    tables, current = [], []
    for line in lines:
        if line.startswith("|"):
            cells = [c.strip().strip("*").strip() for c in line.strip("|").split("|")]
            if not all(re.fullmatch(r"[-: ]+", c) for c in cells):
                current.append(cells)
        elif current:
            tables.append(current)
            current = []
    return tables + ([current] if current else [])


def load_run(run: Path) -> dict:
    """One benchmark run, one model: the values heard per (channel, condition) and the two claims."""
    report = run / "report"
    missing = [p for p in (report / "matched.csv", report / "comparisons.csv") if not p.exists()]
    if missing:
        raise SystemExit(f"{missing[0]} is missing: run `natspeak bench report {run}` first")
    matched, comparisons = read_csv(report / "matched.csv"), read_csv(report / "comparisons.csv")
    kinds = {(r["vendor"], r["simulated"], r["split"]) for r in matched}
    if len(kinds) != 1:
        raise SystemExit(f"{run} mixes models, splits or simulated rows: give one run for each")
    model = kinds.pop()[0].split(" ", 1)[1]
    cells: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in matched:
        cell = cells[r["channel"], r["condition"]]
        cell[0] += int(r["matched"])
        cell[1] += int(r["spans"])
    main = next(c for c in CHANNELS if any(k[0] == c for k in cells))
    claims = {}
    for r in comparisons:
        if r["paired_set"] == "all spans":
            claim = r["comparison"][0]
            claims[r["channel"], claim] = dict(
                first="adaptive", second="redraw" if claim == "A" else "level0", up=int(r["only_first"]),
                down=int(r["only_second"]), points=r["difference_points"], p=float(r["mcnemar_p"]),
                verdict=r["verdict"])
    if not {(main, "A"), (main, "B")} <= set(claims):
        raise SystemExit(f"{run} lacks comparison A or B on {main}: it needs level0, redraw and adaptive")
    values = cells[main, "adaptive"][1]
    return dict(report=report, model=model, main=main, values=values, cells=cells, claims=claims)


def fault_rows(run: dict) -> list[tuple[str, str, int, dict[str, tuple[int, int, int]]]]:
    """(number, label, values, arm -> (fault, clean, unclear)) from patterns.md, or else the same table
    in report.md. A row counted by one recogniser alone is not a two-of-three count, so it is left out."""
    path = run["report"] / "patterns.md"
    source, title = path, "All languages"
    if not path.exists():
        source, title = run["report"] / "report.md", "Faults of form"
    if not md_section(source, title):
        return []
    head, *lines = md_tables(source, title)[0]
    columns = [re.findall(r"`(\w+)`", h) for h in head[2:]]
    out = []
    for label, n, *cells in lines:
        number, label = label.split(" ", 1)
        counted = {arm: tuple(map(int, re.match(r"(\d+) / (\d+) / (\d+)", cell.replace("*", "")).groups()))
                   for arms, cell in zip(columns, cells, strict=True) for arm in arms}
        if "alone" not in label:
            out.append((number, label, int(n), counted))
    return out
