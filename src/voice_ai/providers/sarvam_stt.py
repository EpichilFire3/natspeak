"""Sarvam speech-to-text (Saaras v4) with word timestamps. Schema: docs/vendors/sarvam_stt.md."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from voice_ai.config import get_settings

from ._http import TIMEOUT, Http, VendorError, require_key

URL = "https://api.sarvam.ai/speech-to-text"


@dataclass(frozen=True)
class SttWord:
    text: str  # as transcribed, with any attached punctuation
    start: float
    end: float


class SarvamSTT:
    """The REST endpoint takes clips of up to 30 seconds."""

    name = "sarvam_stt"
    adapter_version = "1"

    def __init__(
        self,
        model: str = "saaras:v4",
        mode: str = "verbatim",  # keeps numbers as spoken, which matches the audio
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model
        self.mode = mode
        self.http = Http(client or httpx.Client(timeout=TIMEOUT), sleep)

    def transcribe(self, audio_path: Path | str, language: str) -> list[SttWord]:
        """Words in order. Words Sarvam could not time are left out. Raises VendorError on any failure."""
        key = require_key(get_settings().sarvam_api_key, "SARVAM_API_KEY")
        path = Path(audio_path)
        answer = self.http.post(
            URL,
            secret=key,
            headers={"api-subscription-key": key},
            files={"file": (path.name, path.read_bytes(), "audio/wav")},
            data={"model": self.model, "mode": self.mode, "language_code": language,
                  "timestamp_granularity": "word"},
        )
        try:
            words = json.loads(answer)["words"]
            return [
                SttWord(w["text"], float(w["start"]), float(w["end"]))
                for w in words if w["start"] is not None and w["end"] is not None
            ]
        except (ValueError, KeyError, TypeError) as e:
            raise VendorError(f"could not read the answer: {type(e).__name__}: {e}", 200) from None
