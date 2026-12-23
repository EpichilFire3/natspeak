"""Offline speech from the espeak-ng program. It gives no timings."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import soundfile as sf

from voice_ai.contracts import SynthRequest, SynthResult, SynthStatus

from ._common import failed, request_hash, resolve_out_dir, write_wav

_VOICES = {"hi-IN": "hi", "mr-IN": "mr", "gu-IN": "gu", "en-IN": "en"}
_BASE_WPM, _BASE_PITCH, _BASE_AMPLITUDE = 160, 50, 100


class LocalEspeakProvider:
    """Parameters: `pace` (speed factor), `pitch` (espeak's 0-99 scale) and `loudness` (gain factor)."""

    name = "local_espeak"
    models = ["espeak-ng"]
    adapter_version = "1"

    def __init__(self, out_dir: Path | str | None = None, binary: str | None = None, timeout_s: float = 30.0):
        self.out_dir = out_dir
        self.binary = binary or shutil.which("espeak-ng")
        self.timeout_s = timeout_s

    def estimate_cost(self, req: SynthRequest) -> float:
        return 0.0

    def synth(self, req: SynthRequest) -> SynthResult:
        key = request_hash(req, self.adapter_version)
        if not self.binary:
            return failed(key, SynthStatus.error, "espeak-ng is not installed (sudo apt install espeak-ng)")
        try:
            wpm = round(_BASE_WPM * float(req.params.get("pace", 1.0)))
            pitch = round(float(req.params.get("pitch", _BASE_PITCH)))
            amplitude = round(_BASE_AMPLITUDE * float(req.params.get("loudness", 1.0)))
        except (TypeError, ValueError) as e:
            return failed(key, SynthStatus.rejected, f"bad parameter: {e}", 400)
        voice = _VOICES[req.language] if req.voice == "default" else req.voice
        folder = resolve_out_dir(self.out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        raw, path = folder / f"{key}.raw.wav", folder / f"{key}.wav"
        # The text goes in on stdin, so text that starts with "-" cannot be read as an option.
        cmd = [self.binary, "-v", voice, "-s", str(wpm), "-p", str(pitch), "-a", str(amplitude),
               "-b", "1", "-w", str(raw), "--stdin"]
        t0 = time.perf_counter()
        try:
            done = subprocess.run(cmd, input=req.text.encode(), capture_output=True, timeout=self.timeout_s)
            if done.returncode:
                return failed(key, SynthStatus.error, done.stderr.decode(errors="replace").strip())
            audio, sr = sf.read(raw, dtype="float32")
        except (OSError, subprocess.TimeoutExpired, sf.LibsndfileError) as e:
            return failed(key, SynthStatus.error, f"espeak-ng failed: {e}")
        finally:
            raw.unlink(missing_ok=True)
        write_wav(path, audio, sr)
        return SynthResult(
            request_hash=key, audio_path=path, sample_rate=sr, duration_s=len(audio) / sr,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
