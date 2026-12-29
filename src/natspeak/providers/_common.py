"""Helpers shared by the providers. Sibling modules are imported lazily, so providers work on their own."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from natspeak.contracts import SynthRequest, SynthResult, SynthStatus

# Letters, marks and digits; joiners, apostrophes and hyphens only inside a word. The danda is punctuation.
_CH = r"[A-Za-z0-9À-ɏ\u0900-\u0963\u0966-\u097F\u200c\u200d]"
_WORD = re.compile(rf"{_CH}+(?:['’-]{_CH}+)*")


def words_in(text: str) -> list[tuple[str, int, int]]:
    """(word, char_start, char_end) for each word, from text/tokens.py when it is available."""
    try:
        from natspeak.text.tokens import tokenize_words
    except ImportError:
        return [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]
    return [(w, s, e) for w, s, e in tokenize_words(text)]


def request_hash(req: SynthRequest, adapter_version: str) -> str:
    try:
        from natspeak.cache.store import request_hash as shared
    except ImportError:
        return hashlib.sha256(f"{adapter_version}\n{req.model_dump_json()}".encode()).hexdigest()
    return shared(req, adapter_version)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """Write a float32 WAV whose bytes depend only on the audio.

    natspeak.audio.write_wav goes through libsndfile, which stamps the current time into the file (the PEAK
    chunk), so the same audio would get a different audio_sha256 each second. scipy writes no such chunk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        wavfile.write(tmp, sr, audio.astype(np.float32))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@lru_cache(maxsize=1)
def _default_out_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="natspeak_"))


def resolve_out_dir(out_dir: Path | str | None) -> Path:
    """Use out_dir, or one temporary folder per process."""
    return Path(out_dir) if out_dir is not None else _default_out_dir()


def failed(
    req_hash: str, status: SynthStatus, detail: str, code: int | None = None, latency_ms: float = 0.0
) -> SynthResult:
    return SynthResult(
        request_hash=req_hash, status=status, error_code=code, error_detail=detail, latency_ms=latency_ms
    )
