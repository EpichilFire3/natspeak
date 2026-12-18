"""Interfaces between workstreams, v1. See models.py for the data shapes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .models import CheckResult, Language, SynthRequest, SynthResult, Timing


@runtime_checkable
class Provider(Protocol):
    name: str
    models: list[str]

    def synth(self, req: SynthRequest) -> SynthResult:
        """Return a result for every outcome. A vendor 4xx is status=rejected, not an exception."""
        ...

    def estimate_cost(self, req: SynthRequest) -> float:
        """Estimated cost in INR. Makes no network call."""
        ...


@runtime_checkable
class Aligner(Protocol):
    name: str

    def align(self, audio_path: Path, text: str, language: Language) -> Timing: ...


@runtime_checkable
class WarpBackend(Protocol):
    """Analyse once, edit, then resynthesise. `state` is backend-private."""

    name: str

    def analyse(self, audio: np.ndarray, sr: int) -> Any: ...

    def resynthesise(
        self,
        state: Any,
        time_map: list[tuple[float, float]],
        f0_edit: list[tuple[float, float]],
    ) -> np.ndarray:
        """Return mono float32 audio.

        time_map: (source_s, target_s) anchors, increasing in both, interpolated linearly. Empty = identity.
        f0_edit: (source_s, semitones) anchors, interpolated linearly, held flat outside. Empty = no change.
        Formants are preserved.
        """
        ...


@runtime_checkable
class QualityCheck(Protocol):
    name: str

    def __call__(self, audio: np.ndarray, sr: int, **context: Any) -> CheckResult: ...
