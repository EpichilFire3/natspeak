"""Measure warp CPU cost: `python -m natspeak.warp.perf` prints the table used in docs/perf.md."""

from __future__ import annotations

import os
import time
from collections.abc import Callable

# One thread, so process time means the work done and not how many cores BLAS kept busy.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

REPEATS = 1
MARKED = "आज *मौसम* बहुत // अच्छा है, {rate 0.85}हम {pitch +2st}बाज़ार{/pitch}{/rate} [pause 600ms] जाएंगे।"


def cpu_seconds(fn: Callable[[], object], repeats: int = REPEATS) -> float:
    """Median process time of `fn`, after one warm-up call."""
    fn()
    times = []
    for _ in range(repeats):
        start = time.process_time()
        fn()
        times.append(time.process_time() - start)
    return sorted(times)[len(times) // 2]


def main() -> None:
    from natspeak.contracts import SynthRequest
    from natspeak.providers.synthetic import SyntheticProvider

    from . import get_backend, parse
    from .apply import WarpConfig, apply_markup

    print("| Backend | Clip (s) | Analysis | Resynthesis | Full warp |")
    print("| --- | --- | --- | --- | --- |")
    for name in ("world", "psola"):
        backend = get_backend(name)
        for copies in (1, 3, 6):
            doc = parse(" ".join([MARKED] * copies))
            req = SynthRequest(provider="synthetic", model="synthetic-v1", text=doc.plain_text)
            clip = SyntheticProvider().render(req)
            audio, sr, length = clip.audio, clip.sr, len(clip.audio) / clip.sr
            state = backend.analyse(audio, sr)
            edits = ([(0.0, 0.0), (length, length * 1.15)], [(0.0, 2.0)])
            costs = [
                cpu_seconds(lambda a=audio, r=sr, b=backend: b.analyse(a, r)),
                cpu_seconds(lambda s=state, e=edits, b=backend: b.resynthesise(s, *e)),
                cpu_seconds(
                    lambda a=audio, r=sr, t=clip.timing, d=doc, b=backend: apply_markup(
                        a, r, t, d, WarpConfig(), b
                    )
                ),
            ]
            print(
                f"| {name} | {length:.1f} | " + " | ".join(f"{c / length:.3f}" for c in costs) + " |",
                flush=True,
            )


if __name__ == "__main__":
    main()
