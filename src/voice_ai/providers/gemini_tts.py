"""Google Gemini speech generation, through the Interactions API. Schema: docs/vendors/gemini.md."""

from __future__ import annotations

import base64
from typing import Any

from voice_ai.config import get_settings
from voice_ai.contracts import SynthRequest

from ._http import Http, HttpProvider, VendorError, decode_audio, require_key

URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
DEFAULT_VOICE = "Kore"
DEFAULT_RATE = 24_000
_MIME = {"wav": "audio/wav", "pcm": "audio/l16"}
_CHARS_PER_DIGIT = 6  # "7" is one character of text but a whole word of audio


def post_interaction(http: Http, key: str, body: dict[str, Any]) -> str:
    """POST to the Interactions API.

    Google answers a wrong key with 400, the code for a bad request. We report it as 401: the cache keeps 400s
    for good, and a key can be corrected.
    """
    try:
        return http.post(URL, secret=key, json=body, headers={"x-goog-api-key": key})
    except VendorError as e:
        if e.code == 400 and ("API_KEY_INVALID" in e.detail or "API key not valid" in e.detail):
            raise VendorError(e.detail, 401) from None
        raise


def content_blocks(body: Any, kind: str) -> list[dict[str, Any]]:
    """The model's output blocks of one kind (`text` or `audio`). Raises ValueError if it did not finish."""
    status = body.get("status", "completed")
    if status != "completed":
        raise ValueError(f"the interaction ended as {status!r}: {body.get('error')}")
    steps = [s for s in body["steps"] if s.get("type") == "model_output"]
    blocks = [c for s in steps for c in s.get("content") or [] if c.get("type") == kind]
    if not blocks:
        raise ValueError(f"the answer has no {kind}")
    return blocks


class GeminiTtsProvider(HttpProvider):
    """`params`: `style` is a direction for the whole text ("speaking slowly"); `sample_rate` and
    `text_normalization` ("auto", "enabled", "disabled") go where the API wants them; others go into the body.

    Pauses are written in the text, as `<short pause>` or `<long pause>`. Gemini returns no timings.
    """

    name = "gemini"
    models = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]
    adapter_version = "1"

    def estimate_cost(self, req: SynthRequest) -> float:
        from voice_ai.cost.guard import estimate_inr

        digits = sum(c.isdigit() for c in req.text)
        return estimate_inr(self.name, req.model, len(req.text) + (_CHARS_PER_DIGIT - 1) * digits)

    def _call(self, req: SynthRequest) -> str:
        key = require_key(get_settings().gemini_api_key, "GEMINI_API_KEY")
        if req.output_format not in _MIME:
            raise ValueError(f"Gemini has no {req.output_format} output; use wav or pcm")
        params = dict(req.params)
        content: dict[str, Any] = {"type": "text", "text": req.text}
        style = params.pop("style", None)
        if style:
            content["annotations"] = [{"type": "speech_metadata", "style": style}]
        audio = {"type": "audio", "mime_type": _MIME[req.output_format],
                 "sample_rate": int(params.pop("sample_rate", DEFAULT_RATE))}
        voice = DEFAULT_VOICE if req.voice == "default" else req.voice
        speech: Any = {"voice": voice, "language": req.language}
        if "text_normalization" in params:  # only the object form of speech_config has this field
            speech["text_normalization"] = params.pop("text_normalization")
        else:
            speech = [speech]
        body = {
            "store": False, "generation_config": {"speech_config": speech}, **params, "model": req.model,
            "input": [{"type": "user_input", "content": [content]}], "response_format": audio,
        }
        return post_interaction(self.http, key, body)

    def _audio(self, req, body):
        data = base64.b64decode(content_blocks(body, "audio")[-1]["data"], validate=True)
        headerless = req.output_format == "pcm" and not data.startswith(b"RIFF")
        rate = int(req.params.get("sample_rate", DEFAULT_RATE))
        return decode_audio(data, rate if headerless else None)
