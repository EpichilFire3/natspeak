"""Checks on one attempt, cheapest tier first. Design: docs/adapt-design.md section 4.

Tier 0 looks only at the audio, tier 1 at the times of the critical spans, tier 2 puts the audio through the
channel simulator and a recogniser. A failed gate in a tier ends the evaluation, so a recogniser call is only
paid for audio that passed the cheaper checks (`force=True` runs every tier, for choosing among finished
attempts).

Check names, which the policy and the report may rely on: tier 0 `loudness`, `peak`, `clicks`, `length`;
tier 1 `rate`, `pause_before`, `pause_after`, `group_pause`, `timing`; tier 2 `span_match`, `recogniser`.
Gates are `loudness`, `clicks`, `length`, `span_match`, `recogniser`, and the tier 1 checks of a measured
target. `peak` is only reported: the finished file is loudness-normalised once, at the end.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from voice_ai.adapt.models import (
    Attempt,
    Channel,
    Check,
    CheckTier,
    ListenerContext,
    Plan,
    Recogniser,
    Scorecard,
    ShapedSpan,
    SpanScore,
    span_rate,
)
from voice_ai.analysis.measures import find_pauses
from voice_ai.analysis.spans import EDGE_TOLERANCE_S, measure_span
from voice_ai.audio import read_wav, write_wav
from voice_ai.channel.sim import PRESETS, simulate
from voice_ai.contracts import Language, SynthStatus, Timing, Utterance
from voice_ai.quality.clicks import detect_clicks
from voice_ai.quality.loudness import measure_lufs, true_peak_dbfs
from voice_ai.stt.base import Transcript
from voice_ai.text.entities import match

# Vendor audio is normalised at the end, so only audio that is all but silent or far too hot fails here.
LOUDNESS_RANGE_LUFS = (-45.0, -5.0)
PEAK_LIMIT_DBFS = -1.0
MIN_PAUSE_S = 0.05
PAUSE_TOLERANCE_MS = 30.0
CLEAN_SNR_DB = 30.0  # what a mock is told when the channel adds no noise


class RecogniserFailed(RuntimeError):
    """The recogniser gave no transcript. `over_budget` marks a refusal by the spend caps."""

    def __init__(self, why: str, over_budget: bool = False):
        self.over_budget = over_budget
        super().__init__(why)


def evaluate(
    attempt: Attempt,
    utterance: Utterance,
    context: ListenerContext,
    timing: Timing | None,
    baseline_s: float | None,
    recogniser: Recogniser | None,
    seed: int = 0,
    *,
    force: bool = False,
) -> Scorecard:
    """Score one attempt. `baseline_s` is the plain reading's duration; None skips the length gate.

    With `recogniser=None` only tiers 0 and 1 run, and the scorecard cannot pass. A recogniser that raises
    is recorded as a failed `recogniser` check, not passed on.
    """
    spans = [SpanScore(span_index=i, kind=s.kind) for i, s in enumerate(utterance.spans)]
    if attempt.status is not SynthStatus.ok or attempt.audio_path is None:
        failed = Check(name="status", passed=False, tier=CheckTier.signal, detail=attempt.error or "no audio")
        return Scorecard(checks=[failed], spans=spans, duration_s=0.0, length_ratio=1.0)

    audio, sr = read_wav(attempt.audio_path)
    duration = len(audio) / sr
    ratio = duration / baseline_s if baseline_s and duration > 0 else 1.0
    card = {"spans": spans, "duration_s": duration, "length_ratio": ratio}

    checks = _signal_checks(audio, sr, attempt, context, ratio if baseline_s else None)
    if not baseline_s:
        checks.append(Check(name="length", passed=False, gate=False, tier=CheckTier.signal,
                            detail="no plain reading to compare with: the length cap is not enforced"))
    if not force and _gate_failed(checks):
        return Scorecard(checks=checks, **card)

    checks += _timing_checks(audio, sr, attempt, utterance, timing, spans)
    if recogniser is None or (not force and _gate_failed(checks)):
        return Scorecard(checks=checks, **card)

    try:
        heard = hear(attempt.audio_path, utterance, attempt.plan, spans, context.channel, recogniser, seed)
    except RecogniserFailed as e:
        name = "recogniser_budget" if e.over_budget else "recogniser"
        checks.append(Check(name=name, passed=False, tier=CheckTier.recogniser, detail=str(e)))
        return Scorecard(checks=checks, **card)

    note = "SIMULATED, not a recogniser's result. " if recogniser.simulated else ""
    for score, span in zip(spans, utterance.spans, strict=True):
        try:
            found = match(str(span.kind), span.value, heard.text, utterance.language)
        except ValueError:  # a kind or value the matcher cannot read: not scored
            continue
        score.correct = found.found
        checks.append(Check(
            name="span_match", passed=found.found, value=found.score, tier=CheckTier.recogniser,
            span_index=score.span_index, target=span.value,
            detail=f"{note}heard {found.heard!r} ({found.how})",
        ))
    return Scorecard(
        checks=checks, recogniser=recogniser.name, transcript=heard.text, simulated=recogniser.simulated,
        stt_cost_inr=heard.cost_inr, stt_latency_ms=heard.latency_ms, **card,
    )


def hear(
    audio_path: Path,
    utterance: Utterance,
    plan: Plan,
    spans: list[SpanScore],
    channel: Channel,
    recogniser: Recogniser,
    seed: int = 0,
) -> Transcript:
    """Put a clean clip through `channel` and transcribe it. The degraded copy is kept beside the clip.

    A mock with `expect` is first told the plan, the measured spans and the noise level.
    """
    spec = replace(PRESETS[Channel(channel).value], seed=seed)
    try:
        clean, sr = read_wav(audio_path)
        line, rate = simulate(clean, sr, spec)
        peak = float(np.abs(line).max(initial=0.0))
        if peak > 1.0:  # noise can push past full scale, and the adapters send 16-bit audio
            line = line * (0.99 / peak)
        path = audio_path.with_name(f"{audio_path.stem}.{spec.name}-s{seed}.wav")
        write_wav(path, line, rate)
        expect = getattr(recogniser, "expect", None)
        if expect is not None:
            snr = CLEAN_SNR_DB if spec.snr_db is None else spec.snr_db
            expect(path, plan, spans, snr, utterance=utterance)
        language: Language = utterance.language
        return recogniser.transcribe(path, language)
    except Exception as e:  # vendor, cache, key, budget or codec: the caller keeps what it already has
        raise RecogniserFailed(f"{type(e).__name__}: {e}", type(e).__name__ == "OverBudget") from e


def _gate_failed(checks: list[Check]) -> bool:
    return any(c.gate and not c.passed for c in checks)


def _signal_checks(
    audio: np.ndarray, sr: int, attempt: Attempt, context: ListenerContext, ratio: float | None
) -> list[Check]:
    tier = CheckTier.signal
    lo, hi = LOUDNESS_RANGE_LUFS
    finite = bool(np.isfinite(audio).all())
    lufs = measure_lufs(audio, sr) if finite else float("nan")
    peak = true_peak_dbfs(audio, sr) if finite else float("nan")
    clicks = detect_clicks(audio, sr, attempt.joins_s)
    checks = [
        Check(name="loudness", tier=tier, passed=bool(lo <= lufs <= hi), target=f"{lo:g} to {hi:g}",
              value=lufs if np.isfinite(lufs) else None, unit="LUFS"),
        Check(name="peak", tier=tier, gate=False, passed=bool(peak <= PEAK_LIMIT_DBFS),
              value=peak if np.isfinite(peak) else None, target=f"<= {PEAK_LIMIT_DBFS:g}", unit="dBFS"),
        Check(tier=tier, **clicks.model_dump()),
    ]
    if ratio is not None:
        cap = context.length_cap
        checks.append(Check(name="length", tier=tier, passed=bool(ratio <= cap + 1e-9), value=ratio,
                            target=f"<= {cap:g}", unit="x plain"))
    return checks


def _timing_checks(
    audio: np.ndarray,
    sr: int,
    attempt: Attempt,
    utterance: Utterance,
    timing: Timing | None,
    scores: list[SpanScore],
) -> list[Check]:
    """Rate and pauses of each first reading. Fills `scores` with what was measured."""
    plan = attempt.plan
    source = ""
    estimated = timing is None
    if estimated:
        try:
            from voice_ai.timing.aligners import get_aligner

            timing = get_aligner("segmenter").align(attempt.audio_path, plan.text, utterance.language)
            source = "times estimated by the offline segmenter"
        except Exception as e:  # a diagnostic tier: no times means no rate, not a failed attempt
            return [Check(name="timing", passed=False, gate=False, tier=CheckTier.timing,
                          detail=f"no word times: {type(e).__name__}: {e}")]
    pauses = find_pauses(audio, sr, min_s=MIN_PAUSE_S)
    checks: list[Check] = []
    for span in plan.spans:
        if span.occurrence or not span.handled:
            continue
        try:
            checks += _one_span(audio, sr, plan, span, timing, pauses, scores[span.span_index], source)
        except ValueError as e:
            checks.append(Check(name="timing", passed=False, gate=False, tier=CheckTier.timing,
                                span_index=span.span_index, detail=str(e)))
    if estimated:  # good enough to report, not to fail an attempt on
        checks = [c.model_copy(update={"gate": False}) for c in checks]
    return checks


def _one_span(
    audio: np.ndarray,
    sr: int,
    plan: Plan,
    span: ShapedSpan,
    timing: Timing,
    pauses: list[tuple[float, float]],
    score: SpanScore,
    source: str,
) -> list[Check]:
    target = span.target
    m = measure_span(audio, sr, timing, span.char_start, span.char_end)
    checks: list[Check] = []

    def add(name: str, passed: bool, value: float, wanted: str, unit: str) -> None:
        gate = target.gates and (name == "rate" or target.pause_gates)
        checks.append(Check(name=name, passed=passed, value=value, target=wanted, unit=unit, detail=source,
                            tier=CheckTier.timing, span_index=span.span_index, gate=gate))

    score.rate_unit = target.rate_unit
    score.rate = span_rate(span.units, m.start_s, m.end_s, m.inner_pauses_s)
    add("rate", score.rate <= target.max_rate + 1e-9, score.rate, f"<= {target.max_rate:g}", target.rate_unit)

    def pause(name: str, value_ms: float | None, wanted_ms: int) -> None:
        if not wanted_ms:
            return
        if value_ms is None:  # nothing was measured, so nothing can fail
            checks.append(Check(name=name, passed=False, gate=False, target=f">= {wanted_ms}", unit="ms",
                                detail="not measurable: noise hides any pause", tier=CheckTier.timing,
                                span_index=span.span_index))
        else:
            add(name, value_ms >= wanted_ms - PAUSE_TOLERANCE_MS, value_ms, f">= {wanted_ms}", "ms")

    def measured(left: float, right: float, unknown: bool) -> float | None:
        length = 1000 * _pause_between(pauses, left, right)
        return None if unknown and not length else length

    # A span that opens or closes the text has no pause on that side: only the clip's own padding.
    if any(c.isalnum() for c in plan.text[: span.char_start]):
        score.pause_before_ms = measured(m.start_s, m.start_s, m.pause_before_s is None)
        pause("pause_before", score.pause_before_ms, target.pause_before_ms)
    if any(c.isalnum() for c in plan.text[span.char_end :]):
        score.pause_after_ms = measured(m.end_s, m.end_s, m.pause_after_s is None)
        pause("pause_after", score.pause_after_ms, target.pause_after_ms)

    gaps: list[float | None] = []
    noisy = any(n.startswith("noise is too close") for n in m.notes)
    for (a0, a1), (b0, b1) in zip(span.groups, span.groups[1:], strict=False):
        end = max((w.end for w in timing.words if w.char_start < a1 and w.char_end > a0), default=None)
        start = min((w.start for w in timing.words if w.char_start < b1 and w.char_end > b0), default=None)
        if end is not None and start is not None:
            gaps.append(measured(end, start, noisy))
    if gaps:
        score.min_group_pause_ms = None if None in gaps else min(gaps)
        pause("group_pause", score.min_group_pause_ms, target.group_pause_ms)
    return checks


def _pause_between(pauses: list[tuple[float, float]], left: float, right: float) -> float:
    """Length of the longest silence that touches the stretch from `left` to `right`, or 0."""
    lo, hi = min(left, right) - EDGE_TOLERANCE_S, max(left, right) + EDGE_TOLERANCE_S
    return max((b - a for a, b in pauses if b >= lo and a <= hi), default=0.0)
