"""Data contracts, v1.1. Log every change in CONTRACT_CHANGES.md.

Conventions
- Times are seconds from the start of the audio. Character offsets are Python str indices
  (code points) into the plain text, half-open: text[char_start:char_end].
- Working audio is mono float32 WAV at the provider's native sample rate.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CONTRACT_VERSION = "1.1.0"

Language = Literal["hi-IN", "mr-IN", "en-IN"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SynthRequest(_Model):
    provider: str
    model: str
    voice: str = "default"
    text: str = Field(min_length=1)
    language: Language = "hi-IN"
    params: dict[str, Any] = Field(default_factory=dict)
    output_format: Literal["wav", "pcm", "mp3"] = "wav"


class SynthStatus(StrEnum):
    ok = "ok"
    rejected = "rejected"  # the vendor refused the request (4xx): evidence for the probe
    error = "error"  # network failure, 5xx after retries, undecodable audio


class _Span(_Model):
    start: float = Field(ge=0)
    end: float = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self):
        if self.end < self.start:
            raise ValueError(f"end {self.end} is before start {self.start}")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start


class WordSpan(_Span):
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    confidence: float = Field(default=1.0, ge=0, le=1)
    interpolated: bool = False  # True when no direct evidence was found for this word


class SyllableSpan(_Span):
    akshara: str
    word_index: int = Field(ge=0)  # index into Timing.words
    nucleus_start: float = Field(ge=0)
    nucleus_end: float = Field(ge=0)


class PhonemeSpan(_Span):
    phoneme: str
    word_index: int | None = None


class Timing(_Model):
    words: list[WordSpan] = Field(default_factory=list)
    syllables: list[SyllableSpan] = Field(default_factory=list)
    phonemes: list[PhonemeSpan] = Field(default_factory=list)
    source: str
    audio_sha256: str | None = None  # sha256 of the WAV file's bytes
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self):
        for i, (a, b) in enumerate(zip(self.words, self.words[1:], strict=False)):
            if b.start < a.start:
                raise ValueError(f"words {i} and {i + 1} are out of order")
        for s in self.syllables:
            if s.word_index >= len(self.words):
                raise ValueError(f"syllable word_index {s.word_index} out of range")
        return self


class SynthResult(_Model):
    request_hash: str
    audio_path: Path | None = None
    sample_rate: int | None = None
    duration_s: float | None = None
    provider_timing: Timing | None = None
    raw_response_path: Path | None = None
    cost_estimate: float = 0.0  # INR
    latency_ms: float = 0.0
    status: SynthStatus = SynthStatus.ok
    error_code: int | None = None
    error_detail: str | None = None


class TagKind(StrEnum):
    pause = "pause"  # value: milliseconds; char_start == char_end
    phrase = "phrase"  # value: None; char_start == char_end
    emphasis = "emphasis"  # value: None
    pitch = "pitch"  # value: semitones, signed
    rate = "rate"  # value: speed factor; 0.85 is slower, so duration is divided by it


class Tag(_Model):
    kind: TagKind
    char_start: int = Field(ge=0)  # offsets into MarkupDoc.plain_text
    char_end: int = Field(ge=0)
    value: float | None = None


class MarkupDoc(_Model):
    plain_text: str
    tags: list[Tag] = Field(default_factory=list)


class Note(_Model):
    """One note or rest of a melody, on the beat grid.

    A note with `syllable` set starts that syllable, or carries it on when the note before has the same
    index (one syllable sung over several notes). A rest has neither `midi` nor `syllable`.
    """

    start_beat: float = Field(ge=0)
    beats: float = Field(gt=0)
    midi: float | None = None  # MIDI note number, 69 = A4 = 440 Hz; fractions are allowed
    syllable: int | None = Field(default=None, ge=0)  # index into the lyric's spoken syllables
    velocity: float = Field(default=1.0, ge=0, le=1.5)  # linear gain on the note

    @model_validator(mode="after")
    def _rest_has_no_syllable(self):
        if self.midi is None and self.syllable is not None:
            raise ValueError("a rest cannot carry a syllable")
        return self

    @property
    def end_beat(self) -> float:
        return self.start_beat + self.beats


class Melody(_Model):
    """Notes in order, without overlaps. Beat 0 is the first downbeat."""

    tempo_bpm: float = Field(gt=20, lt=400)
    beats_per_bar: int = Field(default=4, ge=1)
    tonic_midi: int | None = None  # the note sung as Sa, when the melody came from sargam
    swing: float = Field(default=0.5, ge=0.5, le=0.75)  # where the off-beat half of a beat falls
    notes: list[Note] = Field(default_factory=list)

    @model_validator(mode="after")
    def _in_order(self):
        for i, (a, b) in enumerate(zip(self.notes, self.notes[1:], strict=False)):
            if b.start_beat < a.end_beat - 1e-9:
                raise ValueError(f"notes {i} and {i + 1} overlap")
        return self

    @property
    def total_beats(self) -> float:
        return self.notes[-1].end_beat if self.notes else 0.0

    def seconds(self, beat: float) -> float:
        """Time of a beat position. With swing, the second half of each beat starts late."""
        whole, frac = divmod(beat, 1.0)
        s = self.swing
        bent = frac * 2 * s if frac < 0.5 else s + (frac - 0.5) * 2 * (1 - s)
        return (whole + bent) * 60.0 / self.tempo_bpm


class TestItem(_Model):
    __test__ = False  # not a pytest class

    id: str
    language: Language
    register_: Literal["narration", "dialogue", "question", "list"] = Field(alias="register")
    punctuated: str
    unpunctuated: str
    in_sweep_subset: bool = False
    needs_native_review: bool = True
    hinglish: bool = False

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ProbeRow(_Model):
    """One row per clip x measure."""

    provider: str
    model: str
    voice: str = "default"
    item_id: str
    language: Language
    param: str | None = None  # None for default settings
    value: float | str | None = None
    measure: str  # e.g. f0_median_hz, rate_syl_s, pause_total_s, duration_s
    measured: float | None = None
    baseline: float | None = None
    unit: str = ""
    status: SynthStatus = SynthStatus.ok
    latency_ms: float = 0.0
    request_hash: str = ""
    error_detail: str | None = None


class Verdict(StrEnum):
    works = "works"
    ignored = "ignored"
    rejected = "rejected"
    untested = "untested"


class Capability(_Model):
    provider: str
    model: str
    param: str
    verdict: Verdict
    evidence: str


class CheckResult(_Model):
    name: str
    passed: bool
    value: float | None = None
    target: str = ""
    unit: str = ""
    detail: str = ""


class QualityReport(_Model):
    subject: str  # file or run being checked
    checks: list[CheckResult] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


EXPORTED = [
    SynthRequest, SynthResult, Timing, MarkupDoc, TestItem, ProbeRow, Capability, QualityReport, Melody,
]
