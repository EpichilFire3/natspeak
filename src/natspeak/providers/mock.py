"""Returns a saved clip from fixtures/, or a canned failure. Makes no sound of its own."""

from __future__ import annotations

from pathlib import Path

import soundfile as sf

from natspeak.contracts import SynthRequest, SynthResult, SynthStatus, Timing

from ._common import failed, request_hash

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures"


class MockProvider:
    """`clip` names a fixture pair: <clip>.wav and <clip>.timing.json.

    Set the request parameter `mock_status` to "rejected" or "error" to get that outcome. `calls` keeps every
    request, so a test can check that the cache stopped a second call.
    """

    name = "mock"
    models = ["mock-v1"]
    adapter_version = "1"

    def __init__(self, fixtures_dir: Path | str = FIXTURES, clip: str = "hindi_question"):
        self.fixtures_dir = Path(fixtures_dir)
        self.clip = clip
        self.calls: list[SynthRequest] = []

    def estimate_cost(self, req: SynthRequest) -> float:
        return 0.0

    def synth(self, req: SynthRequest) -> SynthResult:
        self.calls.append(req)
        key = request_hash(req, self.adapter_version)
        status = SynthStatus(req.params.get("mock_status", "ok"))
        if status is not SynthStatus.ok:
            return failed(key, status, f"mock {status}", 400 if status is SynthStatus.rejected else 503)
        wav = self.fixtures_dir / f"{self.clip}.wav"
        info = sf.info(wav)
        saved = self.fixtures_dir / f"{self.clip}.timing.json"
        timing = Timing.model_validate_json(saved.read_text("utf-8"))
        return SynthResult(
            request_hash=key, audio_path=wav, sample_rate=info.samplerate, duration_s=info.duration,
            provider_timing=timing,
        )
