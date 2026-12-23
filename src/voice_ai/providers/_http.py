"""HTTP behaviour shared by the vendor adapters: timeouts, retries, and turning outcomes into results."""

from __future__ import annotations

import io
import json
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
from pydantic import SecretStr

from voice_ai.config import get_settings
from voice_ai.contracts import SynthRequest, SynthResult, SynthStatus, Timing

from ._common import failed, request_hash, resolve_out_dir, sha256_file, write_wav

TIMEOUT = httpx.Timeout(60.0, connect=10.0)
MAX_WAIT_S = 30.0
_BAD_VALUE = (ValueError, TypeError, LookupError, AttributeError, OverflowError)


class MissingKey(RuntimeError):
    """A provider was called without usable credentials."""


class VendorError(RuntimeError):
    """A call failed after any retries. `code` is the HTTP status, or None when no answer came back."""

    def __init__(self, detail: str, code: int | None = None):
        super().__init__(f"HTTP {code}: {detail}" if code else detail)
        self.detail = detail
        self.code = code


def require_key(value: SecretStr | str | None, variable: str) -> str:
    """The key without surrounding spaces. The error for an unusable key does not quote it."""
    secret = (value.get_secret_value() if isinstance(value, SecretStr) else value or "").strip()
    if not secret:
        raise MissingKey(f"{variable} is not set; add it to .env or the environment")
    if not re.fullmatch(r"[!-~]+", secret):
        raise MissingKey(
            f"{variable} contains a space, a control character or a non-ASCII character; copy the key again"
        )
    return secret


def redact(text: str, secrets: Iterable[str] = (), min_length: int = 1) -> str:
    """Replace `secrets` and the configured keys, both as they were typed and without surrounding spaces.

    Secrets shorter than `min_length` are left alone.
    """
    settings = get_settings()
    known = [*secrets]
    keys = (settings.sarvam_api_key, settings.elevenlabs_api_key, settings.groq_api_key,
            settings.gemini_api_key)
    known += [s.get_secret_value() for s in keys if s]
    plain = {f for k in known for f in (k, k.strip())}
    forms = {f for f in plain | {json.dumps(p)[1:-1] for p in plain} if len(f) >= min_length}
    for form in sorted(forms, key=len, reverse=True):
        text = text.replace(form, "[redacted]")
    return text


@dataclass
class Http:
    """POSTs with backoff on 429 and 5xx. Other answers come back at once.

    Network failures are not retried: the vendor may already have billed the request.
    """

    client: httpx.Client
    sleep: Callable[[float], None] = time.sleep
    max_attempts: int = 4
    base_delay_s: float = 1.0

    def post(self, url: str | httpx.URL, *, secret: str, **kw) -> str:
        """The body of a 2xx answer. Anything else raises VendorError. Neither contains `secret`."""
        for attempt in range(self.max_attempts):
            try:
                r = self.client.post(url, **kw)
            except httpx.HTTPError as e:
                raise VendorError(redact(f"{type(e).__name__}: {e}", [secret])) from None
            if not (r.status_code == 429 or r.status_code >= 500) or attempt + 1 == self.max_attempts:
                break
            wait = self.base_delay_s * 2**attempt
            try:
                wait = max(wait, float(r.headers.get("retry-after", 0)))
            except ValueError:
                pass  # Retry-After can also be a date; the plain backoff is fine then
            self.sleep(min(wait, MAX_WAIT_S))
        if not r.is_success:
            raise VendorError(redact(r.text, [secret]), r.status_code)
        # Base64 audio can contain a short placeholder key by chance, but never a real key.
        return redact(r.text, [secret], min_length=12)


def decode_audio(data: bytes, pcm_rate: int | None = None) -> tuple[np.ndarray, int]:
    """Decode to mono float32. `pcm_rate` marks headerless 16-bit little-endian PCM."""
    if pcm_rate:
        return np.frombuffer(data[: len(data) // 2 * 2], "<i2").astype(np.float32) / 32768, pcm_rate
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return audio.mean(axis=1), sr


class HttpProvider:
    """Base for the vendor adapters. A subclass supplies the request and reads the audio from the answer."""

    name: str
    models: list[str]
    adapter_version: str

    def __init__(
        self,
        out_dir: Path | str | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.out_dir = out_dir
        self.http = Http(client or httpx.Client(timeout=TIMEOUT), sleep)

    def estimate_cost(self, req: SynthRequest) -> float:
        from voice_ai.cost.guard import estimate_inr

        return estimate_inr(self.name, req.model, self.billed_chars(req))

    def billed_chars(self, req: SynthRequest) -> int:
        return len(req.text)

    def _call(self, req: SynthRequest) -> str:
        """Send the request and return the answer's body. A bad parameter raises ValueError or TypeError."""
        raise NotImplementedError

    def _audio(self, req: SynthRequest, body: dict) -> tuple[np.ndarray, int]:
        raise NotImplementedError

    def _timing(self, req: SynthRequest, body: dict) -> Timing | None:
        return None

    def synth(self, req: SynthRequest) -> SynthResult:
        """Unusable credentials raise MissingKey; every other outcome is a result.

        A parameter we cannot send is `error`, not `rejected`: the vendor never saw it. If only the timings
        are unreadable, the result is still `ok`, with the reason in `error_detail`.
        """
        key = request_hash(req, self.adapter_version)
        t0 = time.perf_counter()
        try:
            text = self._call(req)
        except VendorError as e:
            refused = e.code is not None and 400 <= e.code < 500
            status = SynthStatus.rejected if refused else SynthStatus.error
            return failed(key, status, e.detail, e.code, _ms(t0))
        except _BAD_VALUE as e:
            return failed(key, SynthStatus.error, redact(f"not sent, bad parameter: {e}"), None, _ms(t0))
        latency = _ms(t0)

        # Save the answer before reading it: it is paid for even if we cannot decode it.
        folder = resolve_out_dir(self.out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path, raw = folder / f"{key}.wav", folder / f"{key}.response.json"
        raw.write_text(text, "utf-8")
        try:
            body = json.loads(text)
            audio, sr = self._audio(req, body)
            if not len(audio):
                raise ValueError("the audio is empty")
        except (*_BAD_VALUE, sf.LibsndfileError) as e:
            detail = f"could not read the answer: {type(e).__name__}: {e}"
            result = failed(key, SynthStatus.error, redact(detail), 200, latency)
            return result.model_copy(update={"raw_response_path": raw})
        write_wav(path, audio, sr)

        timing, note = None, None
        try:
            timing = self._timing(req, body)
        except _BAD_VALUE as e:
            note = redact(f"audio is fine, but its timings are unusable: {type(e).__name__}: {e}")
        if timing:
            timing.audio_sha256 = sha256_file(path)
        return SynthResult(
            request_hash=key, audio_path=path, sample_rate=sr, duration_s=len(audio) / sr,
            provider_timing=timing, raw_response_path=raw, cost_estimate=self.estimate_cost(req),
            latency_ms=latency, error_detail=note,
        )


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000
