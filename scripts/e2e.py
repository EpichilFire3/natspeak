"""Offline end-to-end run: synthesise, probe, align, warp and check. Writes out/e2e/ and exits 1 on a failure.

The warp is judged on its output audio. Each tagged stretch is fenced by pauses, so the stretches are found
again by looking for silence, never by asking the warp where it put them.
"""

from __future__ import annotations

import os
import shutil
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from natspeak.analysis.measures import f0_track, find_pauses
from natspeak.audio import read_wav, sha256_file, write_wav
from natspeak.cli import save_warp
from natspeak.contracts import CheckResult, SynthRequest, SynthStatus, Timing
from natspeak.providers.registry import get_provider
from natspeak.quality.accuracy import alignment_error, pause_accuracy, pitch_shift_accuracy
from natspeak.quality.loudness import normalise_loudness
from natspeak.quality.report import check_file
from natspeak.text.testset import load_testset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "e2e"
LANGUAGES = ("hi-IN", "mr-IN", "hi-IN")
PAUSES_S = (0.6, 0.4, 0.25, 0.3)  # as tagged below; `//` gives 250 ms
PITCH_ST, RATE = 3.0, 0.85
EMPHASIS_ST, EMPHASIS_STRETCH, EMPHASIS_DB = 2.0, 1.15, 2.0
PHRASE_STRETCH = 1.3
ALIGN_TARGET_MS = 20.0
EDGE_S = 0.04  # keeps the pitch ramps out of the comparison


@dataclass
class Row:
    subject: str
    check: CheckResult


rows: list[Row] = []


def add(subject: str, check: CheckResult, name: str | None = None) -> None:
    rows.append(Row(subject, check.model_copy(update={"name": name}) if name else check))


def fail(subject: str, name: str, why: str) -> None:
    add(subject, CheckResult(name=name, passed=False, detail=why))


def within(name: str, value: float, target: float, tolerance: float, unit: str) -> CheckResult:
    return CheckResult(
        name=name, passed=bool(abs(value - target) <= tolerance), value=float(value),
        target=f"{target:.2f} ±{tolerance:g}", unit=unit,
    )


def mark_up(words: list[str]) -> str:
    """Tag a line with all five kinds. Word groups: 0-1 plain, 2-3 pitch, 4-5 plain, 6 emphasis, 7+ rate."""
    w = words
    return (
        f"{w[0]} {w[1]} [pause 600ms] {{pitch +3st}}{w[2]} {w[3]}{{/pitch}} [pause 400ms] {w[4]} {w[5]} // "
        f"*{w[6]}* [pause 300ms] {{rate 0.85}}{' '.join(w[7:])}{{/rate}}"
    )


def f0_between(track: tuple[np.ndarray, np.ndarray], start: float, end: float) -> np.ndarray:
    times, hz = track
    return hz[(times >= start + EDGE_S) & (times <= end - EDGE_S) & (hz > 0)]


def semitones(a: float, b: float) -> float:
    return float(12 * np.log2(a / b))


def level_db(audio: np.ndarray, sr: int, start: float, end: float) -> float:
    return float(10 * np.log10(np.mean(audio[int(start * sr) : int(end * sr)].astype(float) ** 2)))


def judge_warp(subject: str, source: np.ndarray, warped: np.ndarray, sr: int, truth: Timing) -> None:
    """Compare the warped audio with the request. `truth` places the words in the source audio."""
    pauses = find_pauses(warped, sr)
    if len(pauses) != len(PAUSES_S):
        fail(subject, "pauses", f"expected {len(PAUSES_S)} pauses, found {len(pauses)}: {pauses}")
        return
    for i, (want, (a, b)) in enumerate(zip(PAUSES_S, pauses, strict=True)):
        add(subject, pause_accuracy(want, b - a), f"pause {i + 1}")

    w = truth.words
    before, after = f0_track(source, sr), f0_track(warped, sr)
    pitched_before = f0_between(before, w[2].start, w[3].end)
    pitched_after = f0_between(after, pauses[0][1], pauses[1][0])
    shift = semitones(np.median(pitched_after), np.median(pitched_before))
    add(subject, pitch_shift_accuracy(PITCH_ST, shift), "pitch +3 st")
    plain_before = f0_between(before, w[4].start, w[5].end)
    plain_after = f0_between(after, pauses[1][1], pauses[2][0])
    add(subject, pitch_shift_accuracy(0, semitones(np.median(plain_after), np.median(plain_before))),
        "pitch outside the tag")
    peak_before = np.percentile(f0_between(before, w[6].start, w[6].end), 95)
    peak_after = np.percentile(f0_between(after, pauses[2][1], pauses[3][0]), 95)
    add(subject, pitch_shift_accuracy(EMPHASIS_ST, semitones(peak_after, peak_before)), "emphasis peak")

    # Level against the plain stretch before it, which cancels the loudness normalisation.
    before_db = level_db(source, sr, w[6].start, w[6].end) - level_db(source, sr, w[4].start, w[5].end)
    after_db = level_db(warped, sr, pauses[2][1], pauses[3][0])
    after_db -= level_db(warped, sr, pauses[1][1], pauses[2][0])
    add(subject, within("emphasis gain", after_db - before_db, EMPHASIS_DB, 1.0, "dB"))
    last_syllable = [s for s in truth.syllables if s.word_index == 5][-1]
    fixed = last_syllable.start - w[4].start  # this part of the stretch keeps its length
    add(subject, within("syllable before //", pauses[2][0] - pauses[1][1] - fixed,
                        last_syllable.duration * PHRASE_STRETCH, 0.025, "s"))
    add(subject, within("emphasis length", pauses[3][0] - pauses[2][1],
                        (w[6].end - w[6].start) * EMPHASIS_STRETCH, 0.03, "s"))
    last = len(warped) / sr - (len(source) / sr - w[-1].end)  # the clip's tail is outside the tag
    add(subject, within("rate 0.85 length", last - pauses[3][1], (w[-1].end - w[7].start) / RATE, 0.05, "s"))


def run_item(subject: str, provider, language: str, words: list[str]) -> None:
    from natspeak.timing.aligners import get_aligner
    from natspeak.timing.textgrid import read_textgrid, write_textgrid
    from natspeak.warp.apply import apply_markup
    from natspeak.warp.markup import parse

    markup = mark_up(words)
    doc = parse(markup)
    (OUT / f"{subject}.markup.txt").write_text(markup + "\n", "utf-8")
    result = provider.synth(SynthRequest(
        provider=provider.name, model=provider.models[0], text=doc.plain_text, language=language,
    ))
    if result.status is not SynthStatus.ok:
        fail(subject, "synth", f"{result.status.value}: {result.error_detail}")
        return
    raw, sr = read_wav(result.audio_path)
    audio = normalise_loudness(raw, sr)
    wav = OUT / f"{subject}.wav"
    write_wav(wav, audio, sr)
    for check in check_file(wav).checks:
        add(f"{subject} source", check)

    aligned = get_aligner("segmenter").align(wav, doc.plain_text, language)
    (OUT / f"{subject}.aligned.json").write_text(aligned.model_dump_json(indent=2), "utf-8")
    grid = OUT / f"{subject}.TextGrid"
    write_textgrid(aligned, grid, len(audio) / sr)
    e = alignment_error(read_textgrid(grid), aligned)
    add(subject, CheckResult(
        name="TextGrid round trip", passed=e["max_ms"] < 1, value=e["max_ms"], target="< 1", unit="ms",
    ))
    timings = {"aligned": aligned}
    truth = result.provider_timing
    if truth:
        truth = truth.model_copy(update={"audio_sha256": sha256_file(wav)})
        (OUT / f"{subject}.timing.json").write_text(truth.model_dump_json(indent=2), "utf-8")
        e = alignment_error(aligned, truth)
        add(subject, CheckResult(
            name="alignment median", passed=e["median_ms"] <= ALIGN_TARGET_MS, value=e["median_ms"],
            target=f"<= {ALIGN_TARGET_MS:g}", unit="ms", detail=f"p90 {e['p90_ms']:.1f} ms",
        ))
        timings["truth"] = truth

    for kind, timing in timings.items():
        name = f"{subject}.warped-{kind}"
        warped = apply_markup(audio, sr, timing, doc)
        out = OUT / f"{name}.wav"
        save_warp(warped, out)
        for check in check_file(out, warped.joins).checks:
            add(name, check)
        if truth:
            judge_warp(name, audio, read_wav(out)[0], sr, truth)


def run_probe_step() -> None:
    from natspeak.analysis.probe import run_probe

    summary = run_probe(ROOT / "config" / "probe_plan.yaml", OUT / "probe", provider_override="synthetic")
    got = {c.param: c for c in summary.capabilities}
    for param, want in (("pitch", "works"), ("loudness", "ignored")):
        verdict = got[param].verdict.value if param in got else "no verdict"
        check = CheckResult(name=f"{param} verdict", passed=verdict == want, target=want, detail=verdict)
        add("probe", check)


def attempt(subject: str, step, *args) -> None:
    try:
        step(*args)
    except Exception as e:  # keep going, so the summary shows every problem
        traceback.print_exc()
        fail(subject, "completed", f"{type(e).__name__}: {e}")


def write_summary() -> bool:
    ok = bool(rows) and all(r.check.passed for r in rows)
    lines = [
        "# End-to-end summary", "", f"{sum(r.check.passed for r in rows)} of {len(rows)} checks passed.", "",
        "| Subject | Check | Result | Measured | Target | Detail |", "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        c = r.check
        value = "-" if c.value is None else f"{c.value:.2f} {c.unit}"
        result = "pass" if c.passed else "FAIL"
        cells = [r.subject, c.name, result, value, f"{c.target} {c.unit}".strip(), c.detail]
        lines.append("| " + " | ".join(x.replace("|", "\\|").replace("\n", " ") for x in cells) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", "utf-8")
    return ok


def main() -> int:
    os.chdir(ROOT)
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    pool = [i for i in load_testset() if not i.hinglish and len(i.unpunctuated.split()) >= 10]
    chosen = []
    for language in LANGUAGES:
        chosen.append(next(i for i in pool if i.language == language and i not in chosen))
    provider = get_provider("synthetic", out_dir=OUT / "raw")
    for item in chosen:
        attempt(item.id, run_item, item.id, provider, item.language, item.unpunctuated.split())
    shutil.rmtree(OUT / "raw", ignore_errors=True)  # kept above as normalised copies

    if shutil.which("espeak-ng"):
        item = chosen[0]
        name = f"{item.id}-espeak"
        attempt(name, run_item, name, get_provider("local_espeak"), item.language, item.unpunctuated.split())
    attempt("probe", run_probe_step)

    ok = write_summary()
    for r in rows:
        c = r.check
        if not c.passed:
            print(f"FAIL {r.subject}: {c.name}: {c.value} (target {c.target}) {c.detail}")
    print(f"{sum(r.check.passed for r in rows)} of {len(rows)} checks passed; see {OUT / 'summary.md'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
