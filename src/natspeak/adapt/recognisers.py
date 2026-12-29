"""natspeak.stt transcribers as the layer's `Recogniser`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from natspeak.contracts import Language
from natspeak.stt.base import Transcriber, Transcript
from natspeak.stt.registry import get_transcriber

# Sarvam's verbatim mode times every spoken digit and keeps numbers as they were said.
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {"sarvam": {"mode": "verbatim"}}


class SttRecogniser:
    """`name` is "<vendor>:<model>", so two models of one vendor count as two recognisers."""

    def __init__(self, transcriber: Transcriber, model: str | None = None, **params: Any):
        self.transcriber = transcriber
        self.model = model or transcriber.models[0]
        self.params = {**DEFAULT_PARAMS.get(transcriber.name, {}), **params}
        self.simulated = transcriber.name == "mock"  # the scripted mock never listens
        self.name = f"{transcriber.name}:{self.model}"

    def estimate_cost(self, duration_s: float) -> float:
        """List price in INR of one call, which the loop holds against its cost cap before making it."""
        if self.model != self.transcriber.models[0]:
            return self.transcriber.estimate_cost(duration_s, self.model)
        return self.transcriber.estimate_cost(duration_s)

    def transcribe(self, audio_path: Path, language: Language) -> Transcript:
        params = dict(self.params)
        if self.model != self.transcriber.models[0]:
            params["model"] = self.model
        return self.transcriber.transcribe(audio_path, language, **params)


def stt_recogniser(vendor: str, model: str | None = None, **params: Any) -> SttRecogniser:
    """Build one by vendor name ("sarvam", "gemini", "groq"). Calls follow the cache mode and spend caps."""
    return SttRecogniser(get_transcriber(vendor), model, **params)
