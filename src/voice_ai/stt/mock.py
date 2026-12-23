"""A scripted Transcriber for tests and offline runs. It never listens to the audio."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .base import Transcript

Line = str | Transcript
Script = Line | Sequence[Line] | Mapping[str, Line] | Callable[[Path, str], Line]


class MockTranscriber:
    """`script` is one text for every clip, a list used in order, a mapping from file name (with or without
    its suffix) to text, or a function of (audio_path, language). A full Transcript can stand for any text.

    A clip the script does not cover raises LookupError, so a gap in it cannot pass for silence.
    """

    name = "mock"
    models = ["scripted"]

    def __init__(self, script: Script):
        self.script = script
        self.calls: list[tuple[Path, str, dict[str, Any]]] = []

    def estimate_cost(self, duration_s: float) -> float:
        return 0.0

    def transcribe(self, audio_path: Path | str, language: str, **params: Any) -> Transcript:
        path = Path(audio_path)
        answer = self._answer(path, language)
        self.calls.append((path, language, params))
        if isinstance(answer, Transcript):
            return answer
        return Transcript(text=answer, language=language, provider=self.name, model=self.models[0])

    def _answer(self, path: Path, language: str) -> Line:
        s = self.script
        if isinstance(s, Line):
            return s
        if callable(s):
            return s(path, language)
        if isinstance(s, Mapping):
            for key in (path.name, path.stem):
                if key in s:
                    return s[key]
            raise LookupError(f"the script has no transcript for {path.name}")
        if len(self.calls) >= len(s):
            raise LookupError(f"the script has only {len(s)} transcripts")
        return s[len(self.calls)]
