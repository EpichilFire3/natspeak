"""Google Gemini as a Transcriber, through the Interactions API. Schema: docs/vendors/gemini.md."""

from __future__ import annotations

import base64
import json
from typing import Any

from pydantic import BaseModel, ConfigDict

from voice_ai.config import get_settings
from voice_ai.providers._http import require_key
from voice_ai.providers.gemini_tts import content_blocks, post_interaction

from .base import HttpTranscriber, Word, stt_price

_LANGUAGE = {"hi-IN": "Hindi", "mr-IN": "Marathi", "gu-IN": "Gujarati", "en-IN": "Indian English"}
_PROMPT = (
    "Transcribe this {language} audio word for word. Write only what you hear, in the language's own script. "
    "Do not correct, complete or guess: if part of it is unclear, write what it sounds like. "
    "If there is no speech, return an empty transcript."
)


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    transcript: str


class GeminiTranscriber(HttpTranscriber):
    """`gemini-transcribe-1` is a speech-to-text model with word times. Any other model is a general one,
    asked for `{"transcript": ...}` under a JSON schema, and gives no times.

    There is no `temperature`: Google's current models ignore it. `custom_vocabulary` (transcribe models only)
    favours the listed words, so leave it out when checking whether they were audible.
    """

    name = "gemini"
    models = ["gemini-transcribe-1", "gemini-3.5-flash-lite"]
    allowed_params = frozenset({"custom_vocabulary", "thinking_level"})

    def _send(self, wav: bytes, model: str, language: str, params: dict[str, Any]) -> str:
        key = require_key(get_settings().gemini_api_key, "GEMINI_API_KEY")
        audio = {"type": "audio", "data": base64.b64encode(wav).decode(), "mime_type": "audio/wav"}
        dedicated = "transcribe" in model
        wrong = {"thinking_level"} if dedicated else {"custom_vocabulary"}
        if wrong & set(params):
            raise ValueError(f"{model} does not take {wrong.pop()}")
        body: dict[str, Any] = {"model": model, "input": [audio], "store": False}
        if dedicated:
            config = {"language_codes": [language],
                      "mode": {"type": "verbatim", "timestamp_granularities": ["word"]}, **params}
            body["generation_config"] = {"transcription_config": config}
        else:
            body["input"].insert(0, {"type": "text", "text": _PROMPT.format(language=_LANGUAGE[language])})
            body["response_format"] = {
                "type": "text", "mime_type": "application/json",
                "schema": {"type": "object", "properties": {"transcript": {"type": "string"}},
                           "required": ["transcript"]},
            }
            if params:
                body["generation_config"] = params
        return post_interaction(self.http, key, body)

    def _read(self, body: Any, model: str) -> tuple[str, list[Word]]:
        blocks = content_blocks(body, "text")
        text = "".join(b["text"] for b in blocks)
        if "transcribe" not in model:
            return _transcript(text), []
        notes = [a for b in blocks for a in b.get("annotations") or [] if a.get("type") == "word_info"]
        return text, [
            Word(text=a["text"], start=_seconds(a["start_offset"]), end=_seconds(a["end_offset"]))
            for a in notes if "start_offset" in a and "end_offset" in a
        ]

    def _billed(self, body: Any, model: str) -> float | None:
        usage = body["usage"]
        p = stt_price(self.name, model)
        out = usage["total_output_tokens"] + usage.get("total_thought_tokens", 0)
        cost = usage["total_input_tokens"] * p["input_per_mtok"] + out * p["output_per_mtok"]
        return cost / 1e6 * p["rate"]


def _transcript(text: str) -> str:
    """The transcript in a general model's answer, also from inside a code fence or a sentence.

    Raises ValueError unless exactly one JSON object in it is an answer, with nothing extra.
    """
    decoder = json.JSONDecoder(strict=False)  # allows a raw line break inside a string
    found, at = [], text.find("{")
    while at >= 0:
        try:
            value, end = decoder.raw_decode(text, at)
            found.append(value)
        except ValueError:
            end = at + 1
        at = text.find("{", end)
    if len(found) != 1:
        raise ValueError(f"expected one JSON object in the answer, found {len(found)}")
    return _Answer.model_validate(found[0]).transcript


def _seconds(offset: str) -> float:
    """Google writes durations as "0.400s"."""
    return float(offset.removesuffix("s"))
