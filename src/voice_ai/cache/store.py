"""Content-addressed store of vendor responses: <root>/<provider>/<hash>/{request,response}.json, audio.wav.

Modes
- replay: read the cache only; a miss raises CacheMiss. No network.
- record: read the cache; on a miss, call the vendor and store the answer.
- live: always call the vendor; the answer replaces the stored one.

`ok` results are stored, and `rejected` ones when the code says the request itself was refused. Everything
else (network, 5xx, a bad key, no credit, a rate limit) is returned but not stored, so it can be retried.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..audio import read_wav, sha256_file, write_wav
from ..config import CacheMode, get_settings
from ..contracts import Provider, SynthRequest, SynthResult, SynthStatus

if TYPE_CHECKING:
    from ..cost.guard import CostGuard

# These make no network call, so they run in every mode and are never cached.
OFFLINE_PROVIDERS = frozenset({"synthetic", "mock", "local", "local_espeak"})

REQUEST_REFUSED_CODES = frozenset({400, 404, 422})


class CacheMiss(LookupError):
    """Replay mode found no stored response."""

    def __init__(self, provider: str, request_hash: str, root: Path):
        self.provider, self.request_hash = provider, request_hash
        super().__init__(
            f"no cached response for {provider} request {request_hash} in {root}; "
            "set KIT_CACHE_MODE=record to call the vendor and store the answer"
        )


class CacheDamaged(RuntimeError):
    """A stored entry cannot be read. It is never re-recorded silently, since that costs money."""

    def __init__(self, folder: Path, why: str):
        self.folder = folder
        super().__init__(f"damaged cache entry {folder}: {why}; delete the folder to record it again")


def _canonical(value: Any) -> Any:
    """Make 1 and 1.0 hash alike, so a YAML spelling does not change the key."""
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_canonical(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def request_hash(req: SynthRequest, adapter_version: str) -> str:
    key = {**_canonical(req.model_dump(mode="json")), "adapter_version": adapter_version}
    text = json.dumps(key, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def is_offline(provider: Provider) -> bool:
    return provider.name in OFFLINE_PROVIDERS


def adapter_version(provider: Provider) -> str:
    return str(getattr(provider, "adapter_version", "1"))


class CacheStore:
    def __init__(self, root: str | Path | None = None, mode: CacheMode | None = None):
        if root is None or mode is None:
            settings = get_settings()
            root = settings.cache_dir if root is None else root
            mode = mode or settings.kit_cache_mode
        if mode not in ("replay", "record", "live"):
            raise ValueError(f"unknown cache mode {mode!r}; use replay, record or live")
        self.root, self.mode = Path(root), mode

    def entry_dir(self, provider: str, digest: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", provider):
            raise ValueError(f"bad provider name {provider!r}")
        return self.root / provider / digest

    def get(self, provider: str, digest: str) -> SynthResult | None:
        """The stored result, or None if there is none. Raises CacheDamaged if it cannot be read."""
        folder = self.entry_dir(provider, digest)
        if not folder.exists():
            return None
        try:
            data = json.loads((folder / "response.json").read_text("utf-8"))
            for field in ("audio_path", "raw_response_path"):
                if data.get(field):
                    data[field] = str(folder / data[field])
            result = SynthResult.model_validate(data)
            if result.audio_path and not read_wav(result.audio_path)[0].size:
                raise ValueError("audio.wav is empty")
        except (OSError, ValueError, AttributeError, TypeError, RuntimeError) as e:
            raise CacheDamaged(folder, f"{type(e).__name__}: {str(e).splitlines()[0]}") from None
        return result

    def put(self, req: SynthRequest, result: SynthResult, digest: str) -> SynthResult:
        """Store a result and return it pointing at the stored files."""
        if result.status is SynthStatus.error:
            raise ValueError("error results are not cached")
        folder = self.entry_dir(req.provider, digest)
        folder.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=folder.parent, prefix=".tmp-"))
        try:
            stored = result.model_copy(deep=True, update={"request_hash": digest})
            if result.audio_path:
                audio = tmp / "audio.wav"
                if result.audio_path.suffix.lower() == ".wav":
                    shutil.copyfile(result.audio_path, audio)
                else:
                    write_wav(audio, *read_wav(result.audio_path))
                stored.audio_path = Path("audio.wav")
                if stored.provider_timing:
                    stored.provider_timing.audio_sha256 = sha256_file(audio)
            if result.raw_response_path and result.raw_response_path.exists():
                raw = "raw" + result.raw_response_path.suffix
                shutil.copyfile(result.raw_response_path, tmp / raw)
                stored.raw_response_path = Path(raw)
            else:
                stored.raw_response_path = None
            if stored.error_detail:
                stored.error_detail = get_settings().redact(stored.error_detail)
            (tmp / "request.json").write_text(req.model_dump_json(indent=2), "utf-8")
            (tmp / "response.json").write_text(stored.model_dump_json(indent=2), "utf-8")
            if folder.exists():
                old = Path(tempfile.mkdtemp(dir=folder.parent, prefix=".old-"))
                folder.rename(old / "entry")
                tmp.rename(folder)
                shutil.rmtree(old)
            else:
                tmp.rename(folder)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        found = self.get(req.provider, digest)
        assert found is not None
        return found


def _in_store(provider: Provider, store: CacheStore) -> Provider:
    """A provider that keeps unreadable answers (Gemini speech) made to keep them in this store, by its mode.

    Left alone it follows the global settings, so a redraw store would be given the first draw's unreadable
    answer back as if it were its own.
    """
    if not hasattr(provider, "_reads_kept"):
        return provider
    version = adapter_version(provider)
    bound = copy.copy(provider)
    bound._kept = lambda req: store.root / provider.name / f"{request_hash(req, version)}.unreadable.json"
    bound._reads_kept = lambda kept: store.mode != "live" and kept.exists()
    return bound


def cached_synth(
    provider: Provider, req: SynthRequest, store: CacheStore, guard: CostGuard | None = None
) -> SynthResult:
    """Synthesise through the cache. Every vendor call is checked against the spend caps first.

    `guard` defaults to one built from the settings, with its ledger in the store's root.
    """
    digest = request_hash(req, adapter_version(provider))
    if is_offline(provider):
        return provider.synth(req).model_copy(update={"request_hash": digest})
    if store.mode != "live":
        hit = store.get(req.provider, digest)
        if hit is not None:
            return hit
        if store.mode == "replay":
            raise CacheMiss(req.provider, digest, store.root)

    from ..cost.guard import CostGuard, billed_chars
    from ..providers._http import MissingKey

    provider = _in_store(provider, store)
    if guard is None:
        guard = CostGuard.from_settings(store.root / "ledger.jsonl")
    n_chars = billed_chars(provider, req)
    cost = max(guard.estimate(provider.name, req.model, n_chars), provider.estimate_cost(req))
    reservation = guard.reserve(provider.name, req.model, n_chars, cost, digest)
    status = "crashed"
    try:
        result = provider.synth(req)
        status = result.status.value
        unsent = (result.error_detail or "").startswith("not sent")
        if status == "error" and result.error_code is None and unsent:
            status = "not sent"  # unlike a network failure, which may have been billed
    except MissingKey:
        status = "not sent"
        raise
    finally:
        # A failed call may still be billed, so only a clear refusal counts as free.
        free = status in (SynthStatus.rejected.value, "not sent")
        chars, charged = (0, 0.0) if free else (n_chars, cost)
        try:
            guard.settle(reservation, provider.name, req.model, chars, charged, status, digest)
        except OSError as e:  # the reservation still counts, so keep the answer that was paid for
            warnings.warn(f"could not settle {guard.ledger_path}: {e}", stacklevel=2)
    if result.status is SynthStatus.error or (
        result.status is SynthStatus.rejected and result.error_code not in REQUEST_REFUSED_CODES
    ):
        return result.model_copy(update={"request_hash": digest})
    return store.put(req, result, digest)
