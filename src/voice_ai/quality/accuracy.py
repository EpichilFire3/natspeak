"""Compare measured values with requested ones. Singing reuses the pitch and onset functions."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..contracts import CheckResult, Timing

PAUSE_TOLERANCE_MS = 30.0
PITCH_TOLERANCE_ST = 0.5


def pause_accuracy(requested_s: float, measured_s: float) -> CheckResult:
    error = abs(measured_s - requested_s) * 1000
    return CheckResult(
        name="pause_accuracy", passed=bool(error <= PAUSE_TOLERANCE_MS + 1e-6), value=float(error),
        target=f"<= {PAUSE_TOLERANCE_MS:g}", unit="ms",
        detail=f"requested {requested_s * 1000:.0f} ms, measured {measured_s * 1000:.0f} ms",
    )


def pitch_shift_accuracy(requested_st: float, measured_st: float) -> CheckResult:
    error = abs(measured_st - requested_st)
    return CheckResult(
        name="pitch_shift_accuracy", passed=bool(error <= PITCH_TOLERANCE_ST + 1e-9),
        value=float(error) if np.isfinite(error) else None, target=f"<= {PITCH_TOLERANCE_ST:g}", unit="st",
        detail=f"requested {requested_st:+.2f} st, measured {measured_st:+.2f} st",
    )


def alignment_error(pred: Timing, truth: Timing) -> dict[str, float]:
    """Word-boundary error (starts and ends) in ms. Words pair by index, so the counts must match."""
    if len(pred.words) != len(truth.words):
        raise ValueError(f"word counts differ: {len(pred.words)} predicted, {len(truth.words)} in the truth")
    if not truth.words:
        raise ValueError("no words to score")
    for i, (p, t) in enumerate(zip(pred.words, truth.words, strict=True)):
        if p.text != t.text:
            raise ValueError(f"word {i} differs: {p.text!r} predicted, {t.text!r} in the truth")
    a = np.array([[w.start, w.end] for w in pred.words])
    b = np.array([[w.start, w.end] for w in truth.words])
    errors = np.abs(a - b).ravel() * 1000
    return {
        "median_ms": float(np.median(errors)), "p90_ms": float(np.percentile(errors, 90)),
        "max_ms": float(errors.max()), "n_boundaries": float(errors.size),
    }


def pitch_error_cents(
    times: Sequence[float] | np.ndarray,
    hz: Sequence[float] | np.ndarray,
    target_hz: float | Sequence[float] | np.ndarray | Callable[[np.ndarray], np.ndarray],
) -> dict[str, float]:
    """Absolute pitch error over frames where both tracks are voiced (> 0).

    `target_hz` is one value, one value per frame, or a function of time.
    """
    t, f = np.asarray(times, float), np.asarray(hz, float)
    raw = target_hz(t) if callable(target_hz) else target_hz
    target = np.broadcast_to(np.asarray(raw, float), f.shape)
    voiced = (f > 0) & (target > 0)
    if not voiced.any():
        return {"median_cents": float("nan"), "p90_cents": float("nan"), "n_frames": 0.0}
    cents = np.abs(1200 * np.log2(f[voiced] / target[voiced]))
    return {
        "median_cents": float(np.median(cents)), "p90_cents": float(np.percentile(cents, 90)),
        "n_frames": float(voiced.sum()),
    }


def onset_error_ms(onsets: Sequence[float], targets: Sequence[float]) -> dict[str, float]:
    """Absolute onset error, paired in order. The counts must match."""
    a, b = np.asarray(onsets, float), np.asarray(targets, float)
    if a.shape != b.shape:
        raise ValueError(f"onset counts differ: {a.size} measured, {b.size} targets")
    if a.size == 0:
        raise ValueError("no onsets to score")
    e = np.abs(a - b) * 1000
    return {"median_ms": float(np.median(e)), "p90_ms": float(np.percentile(e, 90)), "max_ms": float(e.max())}
