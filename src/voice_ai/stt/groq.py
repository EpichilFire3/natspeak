"""Whisper on Groq as a Transcriber. Schema: docs/vendors/groq.md."""

from __future__ import annotations

from typing import Any

from voice_ai.config import get_settings
from voice_ai.providers._http import require_key

from .base import HttpTranscriber, Word

URL = "https://api.groq.com/openai/v1/audio/transcriptions"


class GroqTranscriber(HttpTranscriber):
    """`prompt` guides spelling, so leave it out when checking whether something was audible.

    Whisper writes words even for a clip without speech, and can sound sure of them: docs/vendors/groq.md has
    a measured case. The scores in the raw answer's `segments` are kept as weak evidence only.
    """

    name = "groq"
    models = ["whisper-large-v3", "whisper-large-v3-turbo"]
    allowed_params = frozenset({"prompt", "temperature"})
    default_params = {"temperature": 0}
    adapter_version = "2"

    def _send(self, wav: bytes, model: str, language: str, params: dict[str, Any]) -> str:
        key = require_key(get_settings().groq_api_key, "GROQ_API_KEY")
        form = {
            "model": model, "language": language.split("-")[0], "response_format": "verbose_json",
            "timestamp_granularities[]": ["word", "segment"],
            "temperature": str(params["temperature"]),
        }
        if "prompt" in params:
            form["prompt"] = params["prompt"]
        return self.http.post(
            URL, secret=key, headers={"Authorization": f"Bearer {key}"}, data=form,
            files={"file": ("clip.wav", wav, "audio/wav")},
        )

    def _read(self, body: Any, model: str) -> tuple[str, list[Word]]:
        timed = body.get("words") or []
        return body["text"], [Word(text=w["word"].strip(), start=w["start"], end=w["end"]) for w in timed]
