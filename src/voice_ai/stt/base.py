"""What every speech-to-text adapter shares: the transcript, the cache, and the spend caps.

Answers are kept in <cache>/<name>_stt/<hash>/, under the same modes as speech synthesis (see cache/store.py).
The hash covers the audio's bytes, the model, the language, the parameters and the adapter's version. Only
successes are stored, so a failure can always be tried again.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
import tempfile
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, get_args, runtime_checkable

import httpx
import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field

from voice_ai.audio import read_wav, sha256_file
from voice_ai.cache.store import CacheDamaged, CacheMiss, CacheStore, _canonical
from voice_ai.config import get_settings
from voice_ai.contracts.models import Language
from voice_ai.cost.guard import CostGuard, load_prices
from voice_ai.providers._http import TIMEOUT, Http, VendorError

LANGUAGES = get_args(Language)
_UNREADABLE = (ValueError, TypeError, LookupError, AttributeError)


class Word(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str  # as transcribed, with any attached punctuation
    start: float  # seconds
    end: float


class Transcript(BaseModel):
    text: str
    words: list[Word] = Field(default_factory=list)  # empty if the model gives no times
    language: str  # the language we asked for, not one the vendor detected
    provider: str
    model: str
    cost_inr: float = 0.0  # at list price; a cached transcript keeps the cost of the original call
    latency_ms: float = 0.0  # likewise
    raw_response_path: Path | None = None


@runtime_checkable
class Transcriber(Protocol):
    name: str
    models: list[str]

    def transcribe(self, audio_path: Path | str, language: str, **params: Any) -> Transcript: ...

    def estimate_cost(self, duration_s: float) -> float: ...


def stt_price(provider: str, model: str, prices: dict[str, Any] | None = None) -> dict[str, Any]:
    """The price entry for a model, with the provider's shared fields filled in and `rate` to INR."""
    prices = prices or load_prices()
    entry = prices["speech_to_text"].get(f"{provider}_stt")
    if entry is None:
        raise ValueError(f"no price for {provider}_stt in prices.yaml; add one before calling it")
    own = entry.get("models", {}).get(model, entry.get("default", {}))
    return {**entry, **own, "rate": {"INR": 1.0, "USD": prices["usd_inr"]["rate"]}[entry["currency"]]}


def pcm16_wav(path: Path) -> bytes:
    """The clip as a mono 16-bit WAV. Our own files hold 32-bit floats, which no vendor promises to read."""
    audio, sr = read_wav(path)
    out = io.BytesIO()
    sf.write(out, np.clip(audio, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return out.getvalue()


class HttpTranscriber:
    """Base for the vendor adapters. A subclass sends the clip and reads the text and words from the answer.

    `store` and `guard` default to ones built from the settings at each call.
    """

    name: str
    models: list[str]  # the first is the default
    allowed_params: frozenset[str] = frozenset()
    max_duration_s: float = math.inf
    adapter_version = "1"

    def __init__(
        self,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        store: CacheStore | None = None,
        guard: CostGuard | None = None,
    ):
        self.http = Http(client or httpx.Client(timeout=TIMEOUT), sleep)
        self.store = store
        self.guard = guard

    def _send(self, wav: bytes, model: str, language: str, params: dict[str, Any]) -> str:
        """The vendor's answer. Raises MissingKey, VendorError, or ValueError for an unusable parameter."""
        raise NotImplementedError

    def _read(self, body: Any, model: str) -> tuple[str, list[Word]]:
        raise NotImplementedError

    def _billed(self, body: Any, model: str) -> float | None:
        """The cost in INR according to the answer itself, if it says."""
        return None

    def estimate_cost(self, duration_s: float, model: str | None = None) -> float:
        """List price in INR for one clip."""
        p = stt_price(self.name, model or self.models[0])
        seconds = max(duration_s, p.get("min_billed_s", 0))
        if "input_per_mtok" in p:
            tokens = (p["audio_tokens_per_s"] * p["input_per_mtok"]
                      + p["output_tokens_per_s"] * p["output_per_mtok"])
            return seconds * tokens / 1e6 * p["rate"]
        return seconds / 3600 * p["price"] / p["per_hours"] * p["rate"]

    def transcribe(self, audio_path: Path | str, language: str, **params: Any) -> Transcript:
        """Transcribe a clip, from the cache if possible. `model` picks a model other than the default.

        Raises CacheMiss in replay mode, MissingKey, OverBudget, ValueError for a request we will not send,
        and VendorError when the vendor refuses, cannot be reached, or sends something unreadable.
        """
        path = Path(audio_path)
        model = params.pop("model", None) or self.models[0]
        if language not in LANGUAGES:
            raise ValueError(f"unknown language {language!r}; choose from {', '.join(LANGUAGES)}")
        unknown = set(params) - self.allowed_params
        if unknown:
            raise ValueError(f"{self.name} speech-to-text does not take {', '.join(sorted(unknown))}")

        request = {
            "audio_sha256": sha256_file(path), "provider": self.name, "model": model, "language": language,
            "params": _canonical(params), "adapter_version": self.adapter_version,
        }
        text = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False)
        digest = hashlib.sha256(text.encode()).hexdigest()
        store = self.store or CacheStore()
        folder = store.entry_dir(f"{self.name}_stt", digest)
        if store.mode != "live":
            hit = _load(folder)
            if hit:
                return hit
            if store.mode == "replay":
                raise CacheMiss(f"{self.name}_stt", digest, store.root)

        duration = sf.info(str(path)).duration
        if not 0 < duration <= self.max_duration_s:
            limit = f"{self.name} takes up to {self.max_duration_s} s"
            raise ValueError(f"{path.name} lasts {duration:.1f} s; {limit}")
        wav = pcm16_wav(path)
        cost = self.estimate_cost(duration, model)
        raw, latency, cost = self._paid_call(store, digest, model, cost, wav, language, params)
        try:
            heard, words = self._read(json.loads(raw), model)
        except _UNREADABLE as e:
            kept = folder.with_name(f"{digest}.unreadable.json")  # it was paid for
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(raw, "utf-8")
            why = get_settings().redact(f"{type(e).__name__}: {e}")
            raise VendorError(f"could not read the answer, kept in {kept}: {why}", 200) from None
        result = Transcript(text=heard.strip(), words=words, language=language, provider=self.name,
                            model=model, cost_inr=cost, latency_ms=latency)
        return _save(folder, request, result, raw)

    def _paid_call(
        self, store: CacheStore, digest: str, model: str, cost: float, wav: bytes, language: str,
        params: dict[str, Any],
    ) -> tuple[str, float, float]:
        """Send the clip inside a reservation. Gives the answer, the latency in ms and the cost in INR."""
        guard = self.guard or CostGuard.from_settings(store.root / "ledger.jsonl")
        ledger_name = f"{self.name}_stt"
        reservation = guard.reserve(ledger_name, model, 0, cost, digest)
        charged, status = cost, "crashed"
        t0 = time.perf_counter()
        try:
            raw = self._send(wav, model, language, params)
            status = "ok"
            latency = (time.perf_counter() - t0) * 1000
            try:
                billed = self._billed(json.loads(raw), model)
            except _UNREADABLE:
                billed = None
            charged = cost if billed is None else billed
            return raw, latency, charged
        except VendorError as e:
            # A clear refusal is free. A network failure or a 5xx may still be billed.
            refused = e.code is not None and 400 <= e.code < 500
            charged, status = (0.0, "rejected") if refused else (cost, "error")
            raise
        except (RuntimeError, ValueError, TypeError):  # no usable key, or a parameter we cannot send
            charged, status = 0.0, "not sent"
            raise
        finally:
            try:
                guard.settle(reservation, ledger_name, model, 0, charged, status, digest)
            except OSError as e:  # the reservation still counts, so keep the answer that was paid for
                warnings.warn(f"could not settle {guard.ledger_path}: {e}", stacklevel=2)


def _load(folder: Path) -> Transcript | None:
    if not folder.exists():
        return None
    try:
        result = Transcript.model_validate_json((folder / "response.json").read_text("utf-8"))
        return result.model_copy(update={"raw_response_path": folder / "raw.json"})
    except (OSError, ValueError) as e:
        raise CacheDamaged(folder, f"{type(e).__name__}: {str(e).splitlines()[0]}") from None


def _save(folder: Path, request: dict[str, Any], result: Transcript, raw: str) -> Transcript:
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=folder.parent, prefix=".tmp-"))
    try:
        (tmp / "raw.json").write_text(raw, "utf-8")
        (tmp / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=2), "utf-8")
        answer = result.model_dump_json(indent=2, exclude={"raw_response_path"})
        (tmp / "response.json").write_text(answer, "utf-8")
        try:
            tmp.rename(folder)
        except OSError:  # an entry is there already: live mode, or another process was first
            old = Path(tempfile.mkdtemp(dir=folder.parent, prefix=".old-"))
            folder.rename(old / "entry")
            tmp.rename(folder)
            shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return result.model_copy(update={"raw_response_path": folder / "raw.json"})
