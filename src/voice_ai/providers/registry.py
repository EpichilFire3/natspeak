"""Look up providers by name."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from voice_ai.contracts import Provider

_PROVIDERS = {
    "synthetic": ("synthetic", "SyntheticProvider"),
    "mock": ("mock", "MockProvider"),
    "local_espeak": ("local_espeak", "LocalEspeakProvider"),
    "sarvam": ("sarvam", "SarvamProvider"),
    "elevenlabs": ("elevenlabs", "ElevenLabsProvider"),
    "google_chirp": ("google_chirp", "GoogleChirpProvider"),
    "gemini": ("gemini_tts", "GeminiTtsProvider"),
}
_ALIASES = {"local": "local_espeak", "espeak": "local_espeak", "google": "google_chirp"}


def available() -> list[str]:
    """Names get_provider accepts. A listed provider may still need a key or a binary."""
    return sorted(_PROVIDERS)


def get_provider(name: str, **kw: Any) -> Provider:
    key = _ALIASES.get(name, name)
    if key not in _PROVIDERS:
        raise ValueError(f"unknown provider {name!r}; choose from {', '.join(available())}")
    module, cls = _PROVIDERS[key]
    return getattr(import_module(f"voice_ai.providers.{module}"), cls)(**kw)
