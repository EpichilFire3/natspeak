import hashlib
import subprocess

import numpy as np
import pytest
import soundfile as sf

from voice_ai.contracts import SynthRequest
from voice_ai.providers import local_espeak
from voice_ai.providers.local_espeak import LocalEspeakProvider
from voice_ai.providers.mock import FIXTURES, MockProvider


def req(**kw):
    return SynthRequest(**{"provider": "p", "model": "m", "text": "नमस्ते", **kw})


@pytest.mark.parametrize("clip", ["hindi_question", "marathi_statement"])
def test_mock_returns_a_fixture_that_matches_its_timing(clip):
    r = MockProvider(clip=clip).synth(req())
    assert r.provider_timing.audio_sha256 == hashlib.sha256(r.audio_path.read_bytes()).hexdigest()
    assert r.provider_timing.words[-1].end < r.duration_s
    assert r.audio_path.parent == FIXTURES


@pytest.mark.parametrize("status", ["rejected", "error"])
def test_mock_failures_and_call_log(status):
    p = MockProvider()
    assert p.synth(req(params={"mock_status": status})).status == status
    assert len(p.calls) == 1


def test_espeak_missing_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(local_espeak.shutil, "which", lambda _: None)
    r = LocalEspeakProvider().synth(req())
    assert r.status == "error" and "espeak-ng" in r.error_detail


def test_espeak_command(monkeypatch, tmp_path):
    seen = {}

    def run(cmd, input, **kw):
        seen.update(cmd=cmd, input=input)
        sf.write(cmd[cmd.index("-w") + 1], np.zeros(2205), 22_050)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(local_espeak.subprocess, "run", run)
    provider = LocalEspeakProvider(tmp_path, binary="espeak-ng")
    r = provider.synth(req(language="mr-IN", text="-x", params={"pace": 2}))
    assert r.status == "ok" and r.sample_rate == 22_050 and r.duration_s == pytest.approx(0.1)
    cmd = seen["cmd"]
    assert cmd[cmd.index("-v") + 1] == "mr" and cmd[cmd.index("-s") + 1] == "320"
    assert seen["input"] == b"-x" and "-x" not in cmd
    assert [p.name for p in tmp_path.iterdir()] == [r.audio_path.name]


def test_espeak_failure_is_reported(tmp_path):
    r = LocalEspeakProvider(tmp_path, binary="false").synth(req())
    assert r.status == "error"
