"""Integrated loudness (BS.1770) and oversampled peak."""

from __future__ import annotations

import warnings

import numpy as np
import pyloudnorm as pyln
from scipy.signal import resample_poly

from ..contracts import CheckResult

_BLOCK_S = 0.4
NOT_FINITE = "the audio has NaN or infinite samples"


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Integrated loudness in LUFS; -inf for silence. Clips under 0.4 s are tiled to fill one block."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size == 0 or not np.any(x):
        return float("-inf")
    need = int(np.ceil(_BLOCK_S * sr)) + 1
    if x.size < need:
        x = np.tile(x, int(np.ceil(need / x.size)))
    with np.errstate(divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(pyln.Meter(sr).integrated_loudness(x))


def true_peak_dbfs(audio: np.ndarray, sr: int) -> float:
    """Peak of the 4x oversampled signal in dBFS; -inf for silence."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size == 0:
        return float("-inf")
    peak = max(np.abs(x).max(), np.abs(resample_poly(x, 4, 1)).max())
    return float(20 * np.log10(peak)) if peak > 0 else float("-inf")


def normalise_loudness(audio: np.ndarray, sr: int, target: float = -16.0, peak: float = -1.0) -> np.ndarray:
    """Scale to `target` LUFS, softly limiting peaks that would pass `peak` dBFS. Silence is unchanged."""
    x = np.asarray(audio, dtype=np.float64)
    if not np.isfinite(measure_lufs(x, sr)):
        return x.astype(np.float32)
    # Aim a little under the ceiling: the limiter works on samples, the check on the oversampled signal.
    ceiling = 10 ** ((peak - 0.1) / 20)
    y = x
    for _ in range(40):
        y = y * 10 ** ((target - measure_lufs(y, sr)) / 20)
        if true_peak_dbfs(y, sr) <= peak:
            break
        y = _limit(y, sr, ceiling)
        if abs(measure_lufs(y, sr) - target) < 0.2:
            break
    over = true_peak_dbfs(y, sr) - peak
    if over > 0:
        y = y * 10 ** (-(over + 0.01) / 20)
    return y.astype(np.float32)


def _limit(x: np.ndarray, sr: int, ceiling: float) -> np.ndarray:
    """Look-ahead limiter: a smoothed gain curve, so it adds no clicks."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    up = np.abs(resample_poly(x, 4, 1))[: 4 * x.size].reshape(-1, 4).max(axis=1)
    need = np.minimum(1.0, ceiling / np.maximum(np.maximum(up, np.abs(x)), 1e-12))
    width = max(3, int(0.005 * sr)) | 1
    # The minimum is held over the whole smoothing window, so the average never exceeds the needed gain.
    return x * uniform_filter1d(minimum_filter1d(need, width), width)


def check_loudness(audio: np.ndarray, sr: int, target: float = -16.0, tolerance: float = 1.0) -> CheckResult:
    if not np.isfinite(audio).all():
        return CheckResult(name="loudness", passed=False, detail=NOT_FINITE)
    lufs = measure_lufs(audio, sr)
    return CheckResult(
        name="loudness", passed=bool(abs(lufs - target) <= tolerance),
        value=lufs if np.isfinite(lufs) else None, target=f"{target:g} ±{tolerance:g}", unit="LUFS",
        detail="" if np.isfinite(lufs) else "silent or below the loudness gate",
    )


def check_peak(audio: np.ndarray, sr: int, limit: float = -1.0) -> CheckResult:
    if not np.isfinite(audio).all():
        return CheckResult(name="peak", passed=False, detail=NOT_FINITE)
    peak = true_peak_dbfs(audio, sr)
    return CheckResult(
        name="peak", passed=bool(peak <= limit), value=peak if np.isfinite(peak) else None,
        target=f"<= {limit:g}", unit="dBFS", detail="" if np.isfinite(peak) else "silent",
    )
