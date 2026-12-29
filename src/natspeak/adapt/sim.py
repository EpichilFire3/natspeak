"""A recogniser with a made-up error model, for testing the loop's logic offline.

IT IS A SIMULATION. It never listens to the audio: it takes the text that was to be spoken and breaks each
critical span with a probability computed from the span's measured rate, its group pauses and the channel's
noise level. Nothing it produces says anything about intelligibility. Design: docs/adapt-design.md section 5.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from natspeak.adapt.models import Plan, SpanScore
from natspeak.contracts import Language, SpanKind, Utterance
from natspeak.stt.base import Transcript
from natspeak.text.entities import match

# Fixed rates the error model scales by: the design's starting `phone` targets. They are not the plan's
# targets, because a plan tightens those after a miss, which would make the same reading look faster.
REFERENCE_RATE = {
    SpanKind.phone: 2.5, SpanKind.code: 2.2, SpanKind.amount: 4.0, SpanKind.date: 4.0, SpanKind.time: 4.0,
    SpanKind.quantity: 4.5, SpanKind.name: 4.0, SpanKind.address: 4.0,
}
LOST = "—"  # what a broken span turns into; it matches no value


def p_wrong(rate_ratio: float, units: int, snr_db: float, group_pause_s: float, digit_kind: bool) -> float:
    """p_span = 1 - (1 - p_unit)^n, p_unit = logistic(-3 + 3(x - 1) + 0.25(12 - snr) - 2g)."""
    z = -3 + 3 * (rate_ratio - 1) + 0.25 * (12 - snr_db) - 2 * group_pause_s
    p_unit = 1 / (1 + math.exp(-z))
    n = max(1, units if digit_kind else math.ceil(units / 3))
    return 1 - (1 - p_unit) ** n


def draw(utterance_id: str, span_index: int, seed: int, occurrence: int = 0) -> float:
    """A number in [0, 1) fixed by the arguments, so a lower error probability never breaks a right span."""
    key = f"{utterance_id}|{span_index}|{seed}" + (f"|{occurrence}" if occurrence else "")
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64


class MockRecogniser:
    """Call `expect` for a clip, then `transcribe` it. Everything it returns is marked simulated."""

    simulated = True
    model = "simulated-error-model"

    def __init__(self, name: str = "mock", seed: int = 0):
        self.name, self.seed = name, seed
        self.calls: list[Path] = []
        self._expected: dict[Path, str] = {}

    def expect(
        self, audio_path: Path, plan: Plan, spans: list[SpanScore], snr_db: float, *, utterance: Utterance
    ) -> None:
        measured = {s.span_index: s for s in spans}
        text, at = [], 0
        for span in sorted(plan.spans, key=lambda s: s.char_start):
            truth = utterance.spans[span.span_index]
            score = measured.get(span.span_index)
            rate = score.rate if score else None
            gap = score.min_group_pause_ms if score else None
            # An unmeasured rate counts as exactly at the reference.
            p = p_wrong(
                rate / REFERENCE_RATE[truth.kind] if rate else 1.0,
                span.units or len(truth.value), snr_db, (gap or 0.0) / 1000,
                span.target.rate_unit == "digits_s",
            )
            said = plan.text[span.char_start : span.char_end]
            if draw(utterance.id, span.span_index, self.seed, span.occurrence) < p:
                said = LOST
            elif not match(str(truth.kind), truth.value, said, utterance.language).found:
                said = truth.value  # the matcher cannot read this spoken form; the span was still "heard"
            text += [plan.text[at : span.char_start], said]
            at = span.char_end
        self._expected[Path(audio_path)] = "".join([*text, plan.text[at:]])

    def transcribe(self, audio_path: Path, language: Language) -> Transcript:
        path = Path(audio_path)
        if path not in self._expected:
            raise LookupError(f"the mock was not told what to expect in {path.name}")
        self.calls.append(path)
        return Transcript(
            text=self._expected[path], language=language, provider=f"simulated:{self.name}", model=self.model
        )
