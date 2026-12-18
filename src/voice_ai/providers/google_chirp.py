"""Google Cloud Text-to-Speech, Chirp 3 HD voices. Schema: docs/vendors/google_chirp.md."""

from __future__ import annotations

import base64
import json
import math
import time
from itertools import pairwise
from pathlib import Path
from xml.sax.saxutils import escape

from voice_ai.config import get_settings
from voice_ai.contracts import SynthRequest

from ._common import words_in
from ._http import HttpProvider, MissingKey, VendorError, decode_audio, require_key

URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
DEFAULT_SPEAKER = "Leda"
_AUDIO_CONFIG = {
    "speakingRate", "pitch", "volumeGainDb", "sampleRateHertz", "effectsProfileId", "audioEncoding",
}
_INPUT_PARAMS = {"ssml", "markup", "breaks", "break_ms"}  # these shape `input`, never the body itself
_ENCODING = {"wav": "LINEAR16", "pcm": "LINEAR16", "mp3": "MP3"}
_DECODABLE = {"LINEAR16", "MP3", "MULAW", "ALAW"}  # the last two come with a WAV header


def ssml_with_breaks(text: str, breaks: list[tuple[int, float]]) -> str:
    """Wrap text in <speak>, with a pause at each (char offset, milliseconds)."""
    out, pos = [], 0
    for at, ms in sorted(breaks, key=lambda b: b[0]):
        if not (0 <= at <= len(text) and 0 <= float(ms) < math.inf):
            raise ValueError(f"a break needs an offset inside the text and a length in ms, got {[at, ms]!r}")
        out += [escape(text[pos:at]), f'<break time="{int(ms)}ms"/>']
        pos = at
    return f"<speak>{''.join(out)}{escape(text[pos:])}</speak>"


def break_offset(text: str) -> int:
    """Where `break_ms` goes: the gap between words nearest the middle that has no punctuation in it.

    Punctuation brings its own pause, which would hide the effect of the break. If every gap has some, the
    nearest gap is used; a single word gets the break at its end.
    """
    words = words_in(text)
    gaps = [(a[2], text[a[2] : b[1]]) for a, b in pairwise(words)]
    ends = [at for at, gap in gaps if gap.isspace()] or [at for at, _ in gaps] or [w[2] for w in words]
    return min(ends or [len(text)], key=lambda at: abs(at - len(text) / 2))


class GoogleChirpProvider(HttpProvider):
    """Parameters: `breaks` ([[char_offset, ms], ...], sent as SSML), `break_ms` (one more break of that
    length, placed by `break_offset`), `ssml` or `markup` (sent in place of the text), and `pace` or any
    AudioConfig field. Others go to the top level of the body. There are no timings in the answer.

    The access token comes from the service-account file that GOOGLE_APPLICATION_CREDENTIALS names.
    """

    name = "google_chirp"
    models = ["chirp3-hd"]
    adapter_version = "1"

    def __init__(self, *args, token: str | None = None, **kw):
        super().__init__(*args, **kw)
        self._token = token
        self._expires = float("inf") if token else 0.0

    def _input(self, req: SynthRequest) -> dict:
        for kind in ("ssml", "markup"):
            if kind in req.params:
                return {kind: req.params[kind]}
        breaks = list(req.params.get("breaks") or [])
        if req.params.get("break_ms") is not None:
            breaks.append((break_offset(req.text), req.params["break_ms"]))
        if breaks:
            return {"ssml": ssml_with_breaks(req.text, breaks)}
        return {"text": req.text}

    def billed_chars(self, req: SynthRequest) -> int:
        try:
            return len(next(iter(self._input(req).values())))
        except (ValueError, TypeError, LookupError):  # synth reports the bad parameter
            return len(req.text)

    def _call(self, req: SynthRequest) -> str:
        params = {k: v for k, v in req.params.items() if k not in _INPUT_PARAMS}
        if "pace" in params:
            params["speakingRate"] = params.pop("pace")
        audio = {"audioEncoding": _ENCODING[req.output_format]}
        audio |= {k: params.pop(k) for k in list(params) if k in _AUDIO_CONFIG}
        if audio["audioEncoding"] not in _DECODABLE:
            raise ValueError(f"audioEncoding {audio['audioEncoding']!r} cannot be decoded here")
        speaker = DEFAULT_SPEAKER if req.voice == "default" else req.voice
        voice = speaker if "-" in speaker else f"{req.language}-Chirp3-HD-{speaker}"
        body = {
            **params,
            "input": self._input(req),
            "voice": {"languageCode": req.language, "name": voice},
            "audioConfig": audio,
        }
        token = require_key(self._access_token(), "the Google access token")
        return self.http.post(URL, secret=token, json=body, headers={"Authorization": f"Bearer {token}"})

    def _audio(self, req, body):
        return decode_audio(base64.b64decode(body["audioContent"], validate=True))

    def _access_token(self) -> str:
        if self._token and time.time() < self._expires:
            return self._token
        path = get_settings().google_application_credentials
        if not path:
            raise MissingKey(
                "GOOGLE_APPLICATION_CREDENTIALS is not set; point it at a service-account JSON file"
            )
        try:
            import google.auth.transport.requests
            from google.oauth2 import service_account
        except ImportError:
            raise MissingKey(
                "Google sign-in needs two more packages; run `uv sync --extra google`"
            ) from None
        try:
            info = json.loads(Path(path).read_text("utf-8"))
            creds = service_account.Credentials.from_service_account_info(
                info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            creds.refresh(google.auth.transport.requests.Request())
        except (OSError, ValueError) as e:
            raise MissingKey(
                "GOOGLE_APPLICATION_CREDENTIALS does not name a readable service-account file "
                f"({type(e).__name__})"
            ) from None
        except google.auth.exceptions.GoogleAuthError as e:
            raise VendorError(f"Google sign-in failed: {type(e).__name__}") from None
        self._token, self._expires = creds.token, time.time() + 3000
        return self._token
