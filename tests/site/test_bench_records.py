"""The reader of a benchmark run's saved files (scripts/bench_records.py), on a made-up run. No paid call."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bench_records", ROOT / "scripts/bench_records.py")
records = importlib.util.module_from_spec(spec)
spec.loader.exec_module(records)

HITS = {"level0": [1, 0, 0, 1], "redraw": [1, 1, 0, 1], "adaptive": [1, 1, 1, 1]}


def write_run(folder: Path, simulated: bool = False, run_id: str = "fixture", vendor=("sarvam", "bulbul:v3"),
              hits: dict | None = None) -> Path:
    """A tiny hand-made benchmark run, put through the project's own report, so a change of shape shows."""
    from natspeak.adapt.models import BenchRow
    from natspeak.adapt.report import write_report

    rows = [
        BenchRow(run_id=run_id, utterance_id=f"hi-{i // 2}", language="hi-IN", provider=vendor[0],
                 model=vendor[1], channel=channel, condition=condition, span_index=i % 2,
                 kind=("amount", "date")[i % 2], handled=True, correct=bool(ok), transcript="x",
                 recogniser="whisper", simulated=simulated, duration_s=2.0,
                 baseline_duration_s=2.0).model_dump(mode="json")
        for channel in ("phone", "phone_noisy")
        for condition, found in (hits or HITS).items()
        for i, ok in enumerate(found)
    ]
    folder.mkdir()
    (folder / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    (folder / "traces.jsonl").write_text("")
    (folder / "clips.jsonl").write_text("")
    (folder / "run.json").write_text(json.dumps({
        "run_id": run_id, "created": "2026-12-24T12:00:00+00:00", "split": "test",
        "synth_channel": "phone",
        "loop_recognisers": [{"name": "sarvam", "model": "saaras:v4"}], "on_readback_miss": "rephrase"}))
    write_report(folder, folder / "report")
    return folder


def test_a_run_gives_its_model_its_counts_and_its_two_claims(tmp_path):
    run = records.load_run(write_run(tmp_path / "run"))
    assert (run["model"], run["main"], run["values"]) == ("bulbul:v3", "phone", 4)
    heard = {arm: run["cells"]["phone", arm] for arm in HITS}
    assert heard == {"level0": [2, 4], "redraw": [3, 4], "adaptive": [4, 4]}
    b, a = run["claims"]["phone", "B"], run["claims"]["phone", "A"]
    assert (b["second"], b["verdict"], b["up"], b["down"]) == ("level0", "no difference", 2, 0)
    assert (a["second"], a["verdict"], a["up"], a["down"]) == ("redraw", "no difference", 1, 0)


def test_a_run_with_two_models_is_refused(tmp_path):
    run = write_run(tmp_path / "run")
    file = run / "report/matched.csv"
    lines = file.read_text("utf-8").splitlines()
    file.write_text("\n".join([*lines, lines[1].replace("bulbul:v3", "bulbul:v4-flash")]) + "\n", "utf-8")
    with pytest.raises(SystemExit, match="mixes models"):
        records.load_run(run)


def test_a_run_without_a_report_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="natspeak bench report"):
        records.load_run(tmp_path)


def test_fault_rows_leave_out_a_count_by_one_recogniser(tmp_path):
    (tmp_path / "patterns.md").write_text(
        "## All languages\n\n| fault | values | `level0` | `level1` |\n|---|---|---|---|\n"
        "| 1 paise as a decimal | 40 | **12** / 27 / 1 | 0 / 40 / 0 |\n"
        "| 2 clock word, one recogniser alone | 40 | 3 / 37 / 0 | 0 / 40 / 0 |\n", "utf-8")
    assert records.fault_rows({"report": tmp_path}) == [
        ("1", "paise as a decimal", 40, {"level0": (12, 27, 1), "level1": (0, 40, 0)})]
    assert records.fault_rows({"report": tmp_path / "none"}) == []
