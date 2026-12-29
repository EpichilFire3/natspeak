"""Probe charts as PNG files: the verdict table, the change per parameter step, and the default settings.

Texts are labelled by item id, so no Devanagari font is needed.
"""

from __future__ import annotations

import math
import re
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..contracts import ProbeRow, Verdict

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .probe import Judgement

SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES, WASH = "#257de0", "#efefef"
STATUS = {  # colour, sign: the sign and the word carry the meaning too
    Verdict.works: ("#0aac23", "o"),
    Verdict.ignored: ("#fbb315", "s"),
    Verdict.rejected: ("#dc3c3d", "X"),
    Verdict.untested: ("#c2c2c2", "D"),
}
CHANGE_LABEL = {
    "pitch": "Change in median F0 (st)", "rate": "Change in speaking rate (%)",
    "level": "Change in level (dB)", "pause": "Change in total pause (s)",
}
DEFAULT_MEASURES = [
    ("rate_syl_s", "Speaking rate (syllables/s)"), ("f0_range_st", "F0 range (semitones)"),
    ("pause_total_s", "Total pause per text (s)"), ("final_rise_st", "Final F0 movement (semitones)"),
]


def _figure(width: float, height: float) -> Figure:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), facecolor=SURFACE, layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.set_axisbelow(True)


def _jitter(n: int, width: float) -> np.ndarray:
    return np.linspace(-width, width, n) if n > 1 else np.zeros(n)


def _verdicts(judgements: Sequence[Judgement]) -> Figure:
    """One row per parameter: the verdict, then its evidence in full."""
    notes = [textwrap.wrap(j.evidence, 105) for j in judgements]
    heights = [max(len(n), 1) + 1.2 for n in notes]
    total = sum(heights)
    fig = _figure(11, 0.7 + 0.17 * total)
    ax = fig.add_subplot()
    ax.set_xlim(0, 100)
    ax.set_ylim(total, 0)
    ax.axis("off")
    ax.set_title("Does each parameter change the audio?", loc="left", color=INK, fontsize=13)
    y = 0.0
    for j, note, height in zip(judgements, notes, heights, strict=True):
        color, marker = STATUS[j.verdict]
        ax.axhline(y, color=GRID, linewidth=0.8)
        ax.text(0, y + 0.9, j.sweep.param, color=INK, fontsize=10, va="center")
        ax.text(0, y + 1.9, f"{j.provider} {j.model}", color=INK_2, fontsize=7.5, va="center")
        ax.scatter([19], [y + 0.9], s=55, color=color, marker=marker, linewidth=0)
        ax.text(20.5, y + 0.9, j.verdict.value, color=INK, fontsize=10, va="center")
        ax.text(29, y + 0.45, "\n".join(note), color=INK_2, fontsize=8, va="top", linespacing=1.25)
        y += height
    return fig


def _steps(param: str, group: Sequence[Judgement]) -> Figure:
    """Small multiples, one per model: the change for every text at each value, against the noise floor."""
    fig = _figure(max(4.6, 3.9 * len(group)), 3.9)
    axes = fig.subplots(1, len(group), squeeze=False)[0]
    fig.suptitle(f"{param}: measured change", x=0.01, ha="left", color=INK, fontsize=13)
    # Panels that show the same quantity share a scale, so they can be compared by eye.
    reach: dict[str, float] = {}
    for j in group:
        seen = [abs(c) for s in j.steps for c in s.changes] + [2 * j.floor]
        reach[j.sweep.expect] = max(reach.get(j.sweep.expect, 0.0), 1.15 * max(seen))
    for ax, j in zip(axes, group, strict=True):
        _style(ax)
        limit = reach[j.sweep.expect]
        ax.axhspan(-j.floor, j.floor, color=WASH, zorder=0)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for x, step in enumerate(j.steps):
            if not step.changes:
                ax.text(x, 0.04 * limit, "rejected" if step.refused else "no clip", ha="center", va="bottom",
                        fontsize=9, color=INK_2)
                continue
            n = len(step.changes)
            ax.scatter(x + _jitter(n, 0.22), step.changes, s=34, color=SERIES, edgecolor=SURFACE,
                       linewidth=1, zorder=3)
            ax.plot([x - 0.3, x + 0.3], [step.median] * 2, color=INK, linewidth=2, zorder=4)
            ax.text(x + 0.34, step.median, f"{step.median:+.2f}", va="center", fontsize=9, color=INK,
                    zorder=5)
        ax.set_xlim(-0.6, len(j.steps) - 0.2)
        ax.set_ylim(-limit, limit)
        ax.set_xticks(range(len(j.steps)), [f"{s.value:g}" for s in j.steps])
        versus = f"{j.sweep.neutral:g}" if j.sweep.against == "control" else "default settings"
        ax.set_xlabel(f"{param} (change from {versus})", color=INK_2, fontsize=9)
        ax.set_ylabel(CHANGE_LABEL[j.sweep.expect], color=INK_2, fontsize=9)
        ax.set_title(f"{j.provider} {j.model}: {j.verdict.value}", loc="left", color=INK, fontsize=10)
    key = "Dot: one text. Line: median. Grey band: too small or too uncertain to count."
    fig.supxlabel(key, x=0.01, ha="left", color=INK_2, fontsize=8)
    return fig


def _defaults(rows: Sequence[ProbeRow]) -> Figure | None:
    """Small multiples, one per measure: every text at default settings, one line per model."""
    rows = [r for r in rows if r.param is None and r.measured is not None]
    models = list(dict.fromkeys((r.provider, r.model) for r in rows))
    if not models:
        return None
    fig = _figure(11, 1.6 + 2 * (0.45 * len(models) + 0.7))
    fig.suptitle("Default settings, every text", x=0.01, ha="left", color=INK, fontsize=13)
    for ax, (measure, label) in zip(fig.subplots(2, 2).flat, DEFAULT_MEASURES, strict=True):
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for y, model in enumerate(models):
            values = [r.measured for r in rows if (r.provider, r.model) == model and r.measure == measure]
            values = [v for v in values if math.isfinite(v)]
            if not values:
                continue
            ax.scatter(values, y + _jitter(len(values), 0.2), s=26, color=SERIES, edgecolor=SURFACE,
                       linewidth=0.8, zorder=3)
            ax.plot([np.median(values)] * 2, [y - 0.34, y + 0.34], color=INK, linewidth=2, zorder=4)
        ax.set_yticks(range(len(models)), [f"{p}\n{m}" for p, m in models])
        ax.set_ylim(len(models) - 0.45, -0.55)
        if measure == "final_rise_st":
            ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_title(label, loc="left", color=INK, fontsize=10)
    fig.supxlabel("Dot: one text. Line: median.", x=0.01, ha="left", color=INK_2, fontsize=8)
    return fig


def draw_charts(rows: Sequence[ProbeRow], judgements: Sequence[Judgement], out_dir: str | Path) -> list[Path]:
    """Write the charts and return their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Figure | None] = {"defaults": _defaults(rows)}
    if judgements:
        figures["verdicts"] = _verdicts(judgements)
    for param in dict.fromkeys(j.sweep.param for j in judgements):
        group = [j for j in judgements if j.sweep.param == param]
        if any(s.changes for j in group for s in j.steps):  # nothing measured, nothing to plot
            figures["change_" + re.sub(r"\W+", "_", param)] = _steps(param, group)
    paths = []
    for name, fig in figures.items():
        if fig is not None:
            paths.append(out / f"{name}.png")
            fig.savefig(paths[-1], dpi=150)
    return paths
