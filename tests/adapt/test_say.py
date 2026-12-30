"""`natspeak say`, offline: the synthetic voice and the simulated recogniser."""

from __future__ import annotations

from typer.testing import CliRunner

from natspeak.adapt.models import Trace
from natspeak.cli import app


def test_say_writes_audio_scorecard_and_trace(tmp_path):
    text = "आपका कोड 427913 है।"
    done = CliRunner().invoke(app, ["say", text, "--channel", "wideband", "--out", str(tmp_path)])
    assert done.exit_code == 0, done.output
    assert "SIMULATED" in done.output and "code 427913" in done.output
    (folder,) = tmp_path.iterdir()
    assert (folder / "final.wav").exists() and (folder / "scorecard.json").exists()
    trace = Trace.model_validate_json((folder / "trace.json").read_text("utf-8"))
    assert trace.provider == "synthetic" and trace.attempts


def test_say_refuses_groq_in_the_loop(tmp_path):
    done = CliRunner().invoke(app, ["say", "hi-b01", "--recogniser", "groq", "--out", str(tmp_path)])
    assert done.exit_code == 1 and "groq" in done.output


def test_say_uses_natural_speech_unless_told_otherwise(tmp_path):
    text = "Your code is KE-2F2L. Pay on 03/04/2027."
    said = {}
    ways = {"v3": [], "MDY": ["--date-order", "MDY", "--no-repeat"], "v1": ["--style", "v1"]}
    for name, more in ways.items():
        out = tmp_path / name
        done = CliRunner().invoke(app, ["say", text, "-l", "en-IN", "--out", str(out), *more])
        assert done.exit_code == 0, done.output
        trace = Trace.model_validate_json(next(out.glob("*/trace.json")).read_text("utf-8"))
        said[name] = " ".join(trace.attempts[trace.chosen].plan.text.split())
    assert said["v3"].count("K E dash, two F two L") == 2 and "third, April" in said["v3"]
    assert said["MDY"].count("K E dash") == 1 and "fourth, March" in said["MDY"]
    assert "dash" not in said["v1"]


def test_say_keeps_natural_speech_when_asked_again(tmp_path):
    for repeats in ("0", "1", "2"):
        out = tmp_path / repeats
        done = CliRunner().invoke(
            app, ["say", "आपका कोड KE-2F2L-0077 है।", "--repeats", repeats, "--out", str(out)]
        )
        assert done.exit_code == 0, done.output
        trace = Trace.model_validate_json(next(out.glob("*/trace.json")).read_text("utf-8"))
        assert trace.attempts[trace.chosen].plan.text.count("K E डैश") == 2


def test_say_refuses_an_option_the_style_does_not_have(tmp_path):
    for more in (["--style", "v4"], ["--style", "v1", "--no-repeat"], ["--clock", "quarters"]):
        done = CliRunner().invoke(app, ["say", "Code 4554.", "--out", str(tmp_path), *more])
        assert done.exit_code == 1 and "error:" in done.output


def test_say_adds_no_part_of_the_day_the_text_does_not_give(tmp_path):
    said = {}
    for text in ("जाँच 10:15 बजे तय है।", "जाँच 10:15 AM को तय है।"):
        out = tmp_path / str(len(said))
        done = CliRunner().invoke(app, ["say", text, "--out", str(out)])
        assert done.exit_code == 0, done.output
        trace = Trace.model_validate_json(next(out.glob("*/trace.json")).read_text("utf-8"))
        said[len(said)] = " ".join(trace.attempts[trace.chosen].plan.text.replace(",", "").split())
    assert said[0] == "जाँच दस बजकर पंद्रह मिनट पर तय है।"
    assert said[1] == "जाँच सुबह दस बजकर पंद्रह मिनट पर तय है।"


def test_say_writes_short_forms_out_before_it_looks_for_values(tmp_path):
    text = "Loan of ₹1.2 Cr on card ending 4821, due 5-Jan-2026."
    done = CliRunner().invoke(app, ["say", text, "-l", "en-IN", "--out", str(tmp_path)])
    assert done.exit_code == 0, done.output
    assert "amount 12000000" in done.output
    assert "code 4821" in done.output
    assert "date 2026-01-05" in done.output
