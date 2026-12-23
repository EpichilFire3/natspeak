"""`pkit say`, offline: the synthetic voice and the simulated recogniser."""

from __future__ import annotations

from typer.testing import CliRunner

from voice_ai.adapt.models import Trace
from voice_ai.cli import app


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
