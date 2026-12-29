"""Check the WAV files in a folder and write the results as JSON and a Markdown table."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

from ..audio import read_wav
from ..contracts import CheckResult, QualityReport
from .clicks import detect_clicks
from .loudness import check_loudness, check_peak


def check_file(path: str | Path, joins: Sequence[float] = (), subject: str | None = None) -> QualityReport:
    audio, sr = read_wav(path)
    return QualityReport(
        subject=subject or str(path),
        checks=[check_loudness(audio, sr), check_peak(audio, sr), detect_clicks(audio, sr, joins)],
    )


def _joins(wav: Path) -> list[float]:
    """Join times from `<name>.joins.json` beside the WAV (written by `natspeak warp`), if present."""
    side = wav.with_suffix(".joins.json")
    if not side.exists():
        return []
    joins = json.loads(side.read_text("utf-8"))
    if not isinstance(joins, list) or not all(
        isinstance(j, int | float) and not isinstance(j, bool) and math.isfinite(j) for j in joins
    ):
        raise ValueError(f"{side.name} must be a list of finite numbers")
    return joins


def _check_or_fail(wav: Path, subject: str) -> QualityReport:
    """A file that cannot be checked is a failed file, so the rest of the folder still gets checked."""
    try:
        return check_file(wav, _joins(wav), subject)
    except (OSError, ValueError, RuntimeError) as e:
        failed = CheckResult(name="readable", passed=False, detail=f"{type(e).__name__}: {e}")
        return QualityReport(subject=subject, checks=[failed])


def check_dir(path: str | Path) -> list[QualityReport]:
    """Check one WAV, or every WAV under a folder. Raises if there is nothing to check."""
    path = Path(path)
    if path.is_file():
        return [_check_or_fail(path, path.name)]
    if not path.is_dir():
        raise FileNotFoundError(f"{path} does not exist")
    wavs = sorted(path.rglob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"no WAV files under {path}")
    return [_check_or_fail(w, str(w.relative_to(path))) for w in wavs]


def to_markdown(reports: Sequence[QualityReport]) -> str:
    lines = ["| File | Check | Result | Value | Target | Detail |", "| --- | --- | --- | --- | --- | --- |"]
    for r in reports:
        for c in r.checks:
            value = "-" if c.value is None else f"{c.value:.2f} {c.unit}".strip()
            result = "pass" if c.passed else "FAIL"
            cells = [r.subject, c.name, result, value, f"{c.target} {c.unit}".strip(), c.detail]
            lines.append("| " + " | ".join(s.replace("|", "\\|").replace("\n", " ") for s in cells) + " |")
    return "\n".join(lines) + "\n"


def write_report(reports: Sequence[QualityReport], out_dir: str | Path) -> tuple[Path, Path]:
    """Write quality.json and quality.md; return their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    js, md = out / "quality.json", out / "quality.md"
    rows = [r.model_dump(mode="json") | {"passed": r.passed} for r in reports]
    js.write_text(json.dumps(rows, indent=2, ensure_ascii=False), "utf-8")
    md.write_text(to_markdown(reports), "utf-8")
    return js, md
