"""Look up speech-to-text adapters by name."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .base import Transcriber

_TRANSCRIBERS = {
    "sarvam": "SarvamTranscriber",
    "groq": "GroqTranscriber",
    "gemini": "GeminiTranscriber",
    "mock": "MockTranscriber",
}


def available() -> list[str]:
    """Names get_transcriber accepts. A listed one may still need a key."""
    return sorted(_TRANSCRIBERS)


def get_transcriber(name: str, **kw: Any) -> Transcriber:
    if name not in _TRANSCRIBERS:
        raise ValueError(f"unknown transcriber {name!r}; choose from {', '.join(available())}")
    return getattr(import_module(f"voice_ai.stt.{name}"), _TRANSCRIBERS[name])(**kw)
