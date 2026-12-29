"""Sarvam text-to-speech (Bulbul). Schema: docs/vendors/sarvam.md."""

from __future__ import annotations

import base64
import binascii

import numpy as np

from natspeak.config import get_settings
from natspeak.contracts import SynthRequest

from ._http import HttpProvider, decode_audio, require_key

URL = "https://api.sarvam.ai/text-to-speech"
_CODEC = {"wav": "wav", "pcm": "linear16", "mp3": "mp3"}
DEFAULT_RATE = 24_000
_DECODABLE = {"wav", "linear16", "mp3", "flac", None}  # None: Sarvam falls back to WAV
_FILE_START = (b"RIFF", b"ID3", b"fLaC")  # headerless MP3 and PCM pieces can simply be joined


class SarvamProvider(HttpProvider):
    """`params` go into the request body as they are, with no range checks: what Sarvam does with `pitch` and
    `loudness` is what the probe measures. Sarvam returns no timings.
    """

    name = "sarvam"
    models = ["bulbul:v3", "bulbul:v4-flash"]
    adapter_version = "1"

    def _call(self, req: SynthRequest) -> str:
        key = require_key(get_settings().sarvam_api_key, "SARVAM_API_KEY")
        body = {
            "speech_sample_rate": DEFAULT_RATE,
            "output_audio_codec": _CODEC[req.output_format],
            **req.params,
            "text": req.text,
            "language_code": req.language,
            "model": req.model,
        }
        if body["output_audio_codec"] not in _DECODABLE:
            raise ValueError(f"output_audio_codec {body['output_audio_codec']!r} cannot be decoded here")
        if req.voice != "default":
            body["speaker"] = req.voice
        return self.http.post(URL, secret=key, json=body, headers={"api-subscription-key": key})

    def _audio(self, req, body):
        codec = req.params.get("output_audio_codec", _CODEC[req.output_format])
        rate = int(req.params.get("speech_sample_rate") or DEFAULT_RATE)
        parts, rates = [], set()
        for data in _files(body["audios"]):
            headerless = codec == "linear16" and not data.startswith(b"RIFF")
            part, sr = decode_audio(data, rate if headerless else None)
            parts.append(part)
            rates.add(sr)
        if len(rates) > 1:
            raise ValueError(f"the audio parts have different sample rates: {sorted(rates)}")
        return np.concatenate(parts), rates.pop()


def _files(items: list[str]) -> list[bytes]:
    """The audio files in `audios`. The docs disagree on whether items are whole files or pieces of one."""
    try:
        files = [base64.b64decode(i, validate=True) for i in items]
        if files and all(f.startswith(_FILE_START) for f in files):
            return files
    except binascii.Error:
        pass  # one base64 string cut at any character: the pieces decode only when joined
    try:
        return [base64.b64decode("".join(items), validate=True)]
    except binascii.Error:  # each piece has its own padding
        return [b"".join(base64.b64decode(i, validate=True) for i in items)]
