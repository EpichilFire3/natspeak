"""Sarvam speech-to-text (Saaras v4) as a Transcriber. Schema: docs/vendors/sarvam_stt.md."""

from __future__ import annotations

import json
from typing import Any

from voice_ai.config import get_settings
from voice_ai.providers._http import require_key
from voice_ai.providers.sarvam_stt import URL

from .base import HttpTranscriber, Word


class SarvamTranscriber(HttpTranscriber):
    """`mode` is `verbatim` (numbers as spoken, the default), `transcribe` (numbers as digits), `codemix` or
    `translit`. `keyterms` favours the listed words, so leave it out when checking whether they were audible.
    """

    name = "sarvam"
    models = ["saaras:v4"]
    allowed_params = frozenset({"mode", "keyterms"})
    default_params = {"mode": "verbatim"}
    max_duration_s = 30.0

    def _send(self, wav: bytes, model: str, language: str, params: dict[str, Any]) -> str:
        key = require_key(get_settings().sarvam_api_key, "SARVAM_API_KEY")
        form = {"model": model, "mode": params["mode"], "language_code": language,
                "timestamp_granularity": "word"}
        if "keyterms" in params:
            form["keyterms"] = json.dumps(params["keyterms"], ensure_ascii=False)
        return self.http.post(
            URL, secret=key, headers={"api-subscription-key": key}, data=form,
            files={"file": ("clip.wav", wav, "audio/wav")},
        )

    def _read(self, body: Any, model: str) -> tuple[str, list[Word]]:
        """Words Sarvam could not time are left out of the words, but not out of the text."""
        timed = [w for w in body.get("words") or [] if w["start"] is not None and w["end"] is not None]
        return body["transcript"], [Word(**{k: w[k] for k in ("text", "start", "end")}) for w in timed]
