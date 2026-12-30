"""Command line: `natspeak`. Other modules load inside each command, so `doctor` works without them."""

from __future__ import annotations

import importlib
import json
import platform
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from pydantic import ValidationError

from .config import get_settings

app = typer.Typer(
    no_args_is_help=True, pretty_exceptions_show_locals=False,
    help="Prosody toolkit for Hindi, Marathi, Gujarati and Indian English text-to-speech.",
)

LanguageOpt = Annotated[str, typer.Option("--language", "-l", help="hi-IN, mr-IN, gu-IN or en-IN")]
YesOpt = Annotated[bool, typer.Option("--yes", help="Go ahead even if a spend cap would be passed.")]


@contextmanager
def _friendly() -> Iterator[None]:
    """Turn expected failures into one line and exit code 1, with any key redacted."""
    try:
        yield
    except (LookupError, RuntimeError, ValueError, OSError, ImportError, yaml.YAMLError) as e:
        typer.echo(f"error: {_redact(_one_line(e))}", err=True)
        raise typer.Exit(1) from None


def _one_line(e: Exception) -> str:
    if isinstance(e, ValidationError):
        parts = [f"{'.'.join(map(str, p['loc'])) or 'input'}: {p['msg']}" for p in e.errors()]
        return f"invalid {e.title}: " + "; ".join(parts)
    return " ".join(str(e).split()) or type(e).__name__


def _redact(text: str) -> str:
    try:
        return get_settings().redact(text)
    except ValueError:  # the settings themselves are invalid; pydantic hides the input values
        return text


def _waiver(yes: bool):
    from .cost.guard import waive_caps

    return waive_caps() if yes else nullcontext()


def _write_json(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", "utf-8")


def _text_arg(value: str) -> str:
    """The contents of `value` if it names a file, else `value` itself."""
    try:
        path = Path(value)
        if path.is_file():
            return path.read_text("utf-8").strip()
    except OSError:  # too long to be a file name
        pass
    return value.strip()


# ---------------------------------------------------------------- doctor

_IMPORTS = ["numpy", "scipy", "soundfile", "parselmouth", "pyworld", "pyloudnorm", "httpx", "pydantic",
            "yaml", "matplotlib"]
_OPTIONAL_IMPORTS = {"mido": "uv sync --extra music (only singing needs it)"}
_BINARIES = {
    "espeak-ng": "sudo apt install espeak-ng (only the local_espeak provider needs it)",
    "ffmpeg": "sudo apt install ffmpeg (only some MP3 input needs it)",
}


def _importable(name: str) -> str | None:
    """None if the module imports, else the reason."""
    try:
        importlib.import_module(name)
    except Exception as e:  # a broken native library can raise anything
        return f"{type(e).__name__}: {e}"
    return None


def _neural_status() -> tuple[str, str, str, str]:
    from .timing.neural import LICENCE, extra_installed, weights_path

    have = extra_installed()
    cached = "weights downloaded" if weights_path().is_file() else "weights (1.2 GB) download on first use"
    detail = f"{cached}; {LICENCE}, never bundled"
    fix = "" if have else "uv sync --extra neural --inexact (only the mms aligner needs it)"
    return "ok" if have else "missing", "neural aligner (optional)", detail, fix


@app.command()
def doctor() -> None:
    """Check the setup. Exits 1 only for problems that stop the toolkit working offline."""
    failures = 0

    def line(state: str, name: str, detail: str = "", fix: str = "") -> None:
        nonlocal failures
        failures += state == "FAIL"
        typer.echo(f"[{state:^7}] {name}" + (f": {detail}" if detail else ""))
        if fix:
            typer.echo(f"{'':10}fix: {fix}")

    ok = sys.version_info[:2] == (3, 11)
    line("ok" if ok else "FAIL", "Python", platform.python_version(), "" if ok else "uv sync --python 3.11")
    for name in _IMPORTS:
        why = _importable(name)
        line("FAIL" if why else "ok", f"import {name}", why or "", "uv sync" if why else "")
    for name, fix in _OPTIONAL_IMPORTS.items():
        why = _importable(name)
        line("missing" if why else "ok", f"import {name} (optional)", "", fix if why else "")
    line(*_neural_status())
    for name, fix in _BINARIES.items():
        found = shutil.which(name)
        line("ok" if found else "missing", f"{name} (optional)", found or "", "" if found else fix)

    try:
        s = get_settings()
    except ValueError as e:
        line("FAIL", "settings", str(e), "correct the value in .env; see .env.example")
        raise typer.Exit(1) from None
    for name, value in (("SARVAM_API_KEY", s.sarvam_api_key), ("ELEVENLABS_API_KEY", s.elevenlabs_api_key),
                        ("GROQ_API_KEY", s.groq_api_key), ("GEMINI_API_KEY", s.gemini_api_key)):
        line("ok" if value else "missing", name, "present" if value else "absent",
             "" if value else f"add {name} to .env (only live calls need it)")
    notes = {"replay": "cached responses only, no network", "record": "calls vendors on a cache miss",
             "live": "calls vendors every time"}
    line("ok", "cache", f"{s.kit_cache_mode} ({notes[s.kit_cache_mode]}), in {s.cache_dir}")
    line("ok", "caps", f"INR {s.kit_max_spend_inr:g}, Sarvam {s.kit_max_chars_sarvam} characters, "
                       f"ElevenLabs {s.kit_max_chars_elevenlabs} characters")
    typer.echo(f"\n{failures} problem(s) to fix" if failures else "\nReady for offline use")
    if failures:
        raise typer.Exit(1)


# ---------------------------------------------------------------- synth

def _params(pairs: list[str]) -> dict[str, Any]:
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"--param needs name=value, got {pair!r}")
        out[key] = yaml.safe_load(value)
    return out


@app.command()
def synth(
    text: Annotated[str, typer.Argument(help="Text to speak, or a text file.")],
    provider: Annotated[str, typer.Option("--provider", "-p")] = "synthetic",
    model: Annotated[str | None, typer.Option(help="Default: the provider's first model.")] = None,
    voice: str = "default",
    language: LanguageOpt = "hi-IN",
    param: Annotated[list[str] | None, typer.Option(help="name=value; repeat for more.")] = None,
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("out/synth.wav"),
    yes: YesOpt = False,
) -> None:
    """Synthesise text to a WAV, with timing JSON beside it when the provider gives timings."""
    with _friendly(), _waiver(yes):
        from .audio import read_wav, sha256_file, write_wav
        from .cache.store import CacheStore, cached_synth
        from .contracts import SynthRequest, SynthStatus
        from .providers.registry import get_provider

        speaker = get_provider(provider)
        req = SynthRequest(
            provider=speaker.name, model=model or speaker.models[0], voice=voice, text=_text_arg(text),
            language=language, params=_params(param or []),
        )
        result = cached_synth(speaker, req, CacheStore())
        if result.status is not SynthStatus.ok or result.audio_path is None:
            raise RuntimeError(f"{speaker.name} {result.status.value}: {result.error_detail or 'no audio'}")
        write_wav(out, *read_wav(result.audio_path))
        typer.echo(f"wrote {out} ({result.duration_s or 0:.2f} s)")
        if result.provider_timing:
            timing = result.provider_timing.model_copy(update={"audio_sha256": sha256_file(out)})
            side = out.with_suffix(".timing.json")
            _write_json(side, timing.model_dump_json(indent=2))
            typer.echo(f"wrote {side}")
        else:
            typer.echo(f"{speaker.name} returned no timings; use `natspeak align`")


# ---------------------------------------------------------------- estimate and probe

def _plan_calls(plan: Path, provider: str | None = None) -> list[Any]:
    from .analysis.probe import expand_plan, load_plan
    from .text.testset import load_testset

    loaded = load_plan(plan)
    if provider:
        from .providers.registry import get_provider

        speaker = get_provider(provider)
        loaded = loaded.restricted_to(speaker.name, speaker.models)
    return expand_plan(loaded, load_testset())


def _totals(requests: list[Any]) -> dict[tuple[str, str], list[float]]:
    """{(provider, model): [requests, billed characters, INR]}"""
    from .cost.guard import billed_chars
    from .providers.registry import get_provider

    speakers, rows = {}, {}
    for r in requests:
        if r.provider not in speakers:
            speakers[r.provider] = get_provider(r.provider)
        speaker = speakers[r.provider]
        row = rows.setdefault((r.provider, r.model), [0, 0, 0.0])
        row[0] += 1
        row[1] += billed_chars(speaker, r)
        row[2] += speaker.estimate_cost(r)
    return rows


def _uncached(calls: list[Any], store: Any) -> list[Any]:
    """Requests that would reach a vendor. Repeat runs have their own cache folders, as in run_probe."""
    from .cache.store import CacheStore, adapter_version, is_offline, request_hash
    from .providers.registry import get_provider

    speakers: dict[str, Any] = {}
    pending = []
    for call in calls:
        r = call.request
        if r.provider not in speakers:
            speakers[r.provider] = get_provider(r.provider)
        speaker = speakers[r.provider]
        if is_offline(speaker):
            continue
        root = store.root / "_repeats" / str(call.repeat) if call.repeat else store.root
        digest = request_hash(r, adapter_version(speaker))
        if store.mode == "live" or CacheStore(root, store.mode).get(r.provider, digest) is None:
            pending.append(r)
    return pending


@app.command()
def estimate(plan: Annotated[Path, typer.Argument()] = Path("config/probe_plan.yaml")) -> None:
    """Print requests, characters and list-price cost for a probe plan. Makes no calls."""
    with _friendly():
        from .cost.guard import CostGuard

        rows = _totals([c.request for c in _plan_calls(plan)])
        typer.echo(f"{'provider':<14}{'model':<22}{'requests':>9}{'chars':>9}{'INR':>10}")
        for (provider, model), (n, chars, inr) in rows.items():
            typer.echo(f"{provider:<14}{model:<22}{n:>9}{chars:>9}{inr:>10.2f}")
        n, chars, inr = (sum(v[i] for v in rows.values()) for i in range(3))
        typer.echo(f"{'total':<36}{n:>9}{chars:>9}{inr:>10.2f}")
        guard = CostGuard.from_settings()
        spent, used = guard.totals()
        typer.echo(f"\nspend: INR {spent:.2f} used, this plan {inr:.2f}, cap {guard.max_spend_inr:.2f}")
        for name, cap in guard.max_chars.items():
            planned = sum(v[1] for (p, _), v in rows.items() if p == name)
            typer.echo(f"{name} characters: {used.get(name, 0)} used, this plan {planned}, cap {cap}")


@app.command()
def probe(
    plan: Annotated[Path, typer.Option("--plan")] = Path("config/probe_plan.yaml"),
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("out/probe"),
    provider: Annotated[str | None, typer.Option(help="Run the plan on this provider instead.")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print counts and cost only.")] = False,
    yes: YesOpt = False,
) -> None:
    """Measure which parameters each provider obeys; writes probe.csv and capabilities.json."""
    with _friendly(), _waiver(yes):
        from .analysis.probe import run_probe
        from .cache.store import CacheStore
        from .cost.guard import CostGuard

        store = CacheStore()
        if not dry_run and store.mode != "replay":
            # Refuse the whole plan up front instead of stopping half way through it.
            rows = _totals(_uncached(_plan_calls(plan, provider), store))
            guard = CostGuard.from_settings()
            total = sum(v[2] for v in rows.values())
            for name in {p for p, _ in rows}:
                guard.check(name, sum(int(v[1]) for (p, _), v in rows.items() if p == name), total)
        summary = run_probe(plan, out, provider_override=provider, dry_run=dry_run)
        typer.echo(str(summary))


# ---------------------------------------------------------------- align

@app.command()
def align(
    audio: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    text: Annotated[str, typer.Option("--text", "-t", help="The spoken text, or a text file.")],
    language: LanguageOpt = "hi-IN",
    aligner: Annotated[str, typer.Option(help="segmenter or mms (offline), or saaras (paid)")] = "segmenter",
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Default: <audio>.aligned.json")] = None,
    textgrid: Annotated[Path | None, typer.Option(help="Also write a Praat TextGrid here.")] = None,
    score: Annotated[Path | None, typer.Option(help="Corrected TextGrid to score against.")] = None,
    yes: YesOpt = False,
) -> None:
    """Find word and syllable times in a recording of known text."""
    with _friendly(), _waiver(yes):
        from .audio import read_wav
        from .timing.aligners import get_aligner

        spoken = _text_arg(text)
        if not spoken:
            raise ValueError("--text is empty")
        from .cache.store import CacheMiss

        try:
            timing = get_aligner(aligner).align(audio, spoken, language)
        except CacheMiss as e:  # only saaras is cached
            raise RuntimeError(f"saaras is a paid call and this clip is not cached: {e}") from None
        out = out or audio.with_suffix(".aligned.json")
        _write_json(out, timing.model_dump_json(indent=2))
        typer.echo(f"wrote {out} ({len(timing.words)} words, {len(timing.syllables)} syllables)")
        for warning in timing.warnings:
            typer.echo(f"warning: {warning}")
        if textgrid:
            from .timing.textgrid import write_textgrid

            data, sr = read_wav(audio)
            textgrid.parent.mkdir(parents=True, exist_ok=True)
            write_textgrid(timing, textgrid, len(data) / sr)
            typer.echo(f"wrote {textgrid}")
        if score:
            from .quality.accuracy import alignment_error
            from .timing.textgrid import read_textgrid

            e = alignment_error(timing, read_textgrid(score))
            typer.echo(f"word-boundary error: median {e['median_ms']:.1f} ms, p90 {e['p90_ms']:.1f} ms")


# ---------------------------------------------------------------- warp

@app.command()
def warp(
    audio: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    timing: Annotated[Path, typer.Option("--timing", exists=True, dir_okay=False)],
    markup: Annotated[str, typer.Option("--markup", "-m", help="Text with tags, or a text file.")],
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("out/warped.wav"),
    backend: Annotated[str, typer.Option(help="world or psola")] = "world",
) -> None:
    """Apply pause, phrase, emphasis, pitch and rate tags to audio."""
    with _friendly():
        from .audio import read_wav, sha256_file
        from .contracts import Timing
        from .warp import get_backend
        from .warp.apply import apply_markup
        from .warp.markup import MarkupError, parse
        
        marked = _text_arg(markup)
        try:
            doc = parse(marked)
        except MarkupError as e:
            near = marked[max(0, e.position - 10) : e.position + 10]
            raise ValueError(f"markup near {near!r}: {e}") from None
        source = Timing.model_validate_json(timing.read_text("utf-8"))
        if source.audio_sha256 and source.audio_sha256 != sha256_file(audio):
            typer.echo("warning: the timing file was made from different audio", err=True)
        data, sr = read_wav(audio)
        result = apply_markup(data, sr, source, doc, backend=get_backend(backend))
        save_warp(result, out)
        for warning in result.warnings:
            typer.echo(f"warning: {warning}")
        typer.echo(f"wrote {out} ({len(result.audio) / result.sr:.2f} s)")


def save_warp(result: Any, out: Path) -> None:
    """Write the audio, its timing, and the join times that `natspeak check` reads."""
    from .audio import sha256_file, write_wav

    write_wav(out, result.audio, result.sr)
    timing = result.timing.model_copy(update={"audio_sha256": sha256_file(out)})
    _write_json(out.with_suffix(".timing.json"), timing.model_dump_json(indent=2))
    _write_json(out.with_suffix(".joins.json"), json.dumps([float(j) for j in result.joins]))


# ---------------------------------------------------------------- check and sing

@app.command()
def check(
    path: Annotated[Path, typer.Argument(help="A WAV, or a folder of them.")],
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Where to write the report.")] = None,
) -> None:
    """Check loudness, peak and clicks. Exits 1 if anything fails."""
    with _friendly():
        from .quality.report import check_dir, to_markdown, write_report

        reports = check_dir(path)
        typer.echo(to_markdown(reports), nl=False)
        js, md = write_report(reports, out or (path if path.is_dir() else path.parent))
        typer.echo(f"\nwrote {js} and {md}")
    if not all(r.passed for r in reports):
        raise typer.Exit(1)


@app.command()
def sing(
    notes: Annotated[str, typer.Argument(help="Sargam, one beat per token: 'SR G P - | PM G R .'")],
    lyrics: Annotated[str, typer.Argument(help="One syllable per note; ~ carries one over the next note.")],
    language: LanguageOpt = "hi-IN",
    tempo: Annotated[float, typer.Option(help="Beats per minute.")] = 90.0,
    provider: Annotated[str, typer.Option("--provider", "-p")] = "synthetic",
    voice: str = "default",
    preset: Annotated[str, typer.Option(help="robot (hard notes) or smooth (glides and vibrato)")] = "robot",
    backing: Annotated[bool, typer.Option(help="Add drums and bass.")] = True,
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("out/sing.wav"),
    yes: YesOpt = False,
) -> None:
    """Sing lyrics to a line of sargam (a demo). Two ready-made songs: scripts/demo_sing.py."""
    with _friendly(), _waiver(yes):
        from .audio import write_wav
        from .sing.track import make_track

        track = make_track(notes, lyrics, language, tempo, provider, voice=voice, preset=preset,
                           with_backing=backing)
        write_wav(out, track.sung.audio if track.mixed is None else track.mixed, track.sung.sr)
        typer.echo(f"wrote {out}")
        for name, value in track.checks.items():
            typer.echo(f"{name}: " + ("not measured" if value != value else f"{value:.1f}"))


# ---------------------------------------------------------------- say

def _in_order(span: Any, text: str, language: str, order: str | None) -> Any:
    """The span with its date read again in the order asked for, where the figures leave it open."""
    from .text.style_v3 import read_date

    if span.kind != "date":
        return span
    value = read_date(text[span.char_start : span.char_end], language, order)
    return span.model_copy(update={"value": value}) if value else span


@app.command()
def say(
    text: Annotated[str, typer.Argument(help="Text to say, a text file, or a bench utterance id (hi-b01).")],
    language: LanguageOpt = "hi-IN",
    provider: Annotated[str, typer.Option("--provider", "-p")] = "synthetic",
    model: Annotated[str | None, typer.Option(help="Default: the provider's first model.")] = None,
    voice: str = "default",
    channel: Annotated[str, typer.Option(help="wideband, phone or phone_noisy")] = "phone",
    repeats: Annotated[int, typer.Option(help="Times the listener has asked again.")] = 0,
    slow_pace: Annotated[bool, typer.Option("--slow-pace")] = False,
    style: Annotated[
        str, typer.Option(help="How values are said: v3 (natural speech, docs/natural-speech.md), v2 or v1.")
    ] = "v3",
    number_system: Annotated[
        str, typer.Option(help="v3, English: auto (currency, then commas), lakh or million.")
    ] = "auto",
    date_order: Annotated[
        str | None, typer.Option(help="v3: DMY, MDY or YMD for a date its own figures do not settle.")
    ] = None,
    clock: Annotated[
        str, typer.Option(help="v3: numbers, or colloquial (quarter past, half past).")
    ] = "numbers",
    repeat: Annotated[
        bool, typer.Option(help="v3: say each phone number and code again after its sentence.")
    ] = True,
    recogniser: Annotated[str, typer.Option(help="mock (SIMULATED, free) or sarvam[:model] (paid)")] = "mock",
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("out/say"),
    yes: YesOpt = False,
) -> None:
    """Say critical information so that it survives the line: audio, scorecard and trace.

    Style v3 is put to the recogniser first; v1 and v2 only rewrite a plain reading that failed.
    """
    with _friendly(), _waiver(yes):
        import hashlib

        from .adapt.capabilities import load_capabilities
        from .adapt.loop import adapt
        from .adapt.models import ListenerContext
        from .bench.data import LANGUAGES, load
        from .contracts import CriticalSpan, SpanKind, Utterance
        from .providers.registry import get_provider
        from .text import shorthand, style_v3
        from .text.entities import find_entities

        if style not in ("v1", "v2", "v3"):
            raise ValueError(f"style is v1, v2 or v3, not {style!r}")
        options = {"number_system": number_system, "date_order": date_order, "clock": clock, "repeat": repeat}
        given_options = {k: v for k, v in options.items() if v != getattr(style_v3.DEFAULT, k)}
        if given_options and style != "v3":
            raise ValueError(f"{', '.join(given_options)}: only style v3 has this option")
        style_v3.Options(**options)  # refuses an unknown value before anything is made
        if recogniser.partition(":")[0] == "groq":
            raise ValueError("groq allows about 100 calls a day, too few for the loop; use sarvam or mock")
        given = _text_arg(text)
        utterance = next((u for lang in LANGUAGES for u in load(lang) if u.id == given), None)
        if utterance is None:
            if not given:
                raise ValueError("there is nothing to say")
            uid = f"say-{hashlib.sha256(given.encode()).hexdigest()[:8]}"
            if style == "v3":  # the finder does not know ₹1.2 Cr or 5-Jan-2026
                given = shorthand.expand(given, language)
            spans = [
                CriticalSpan(kind=e.kind, value=e.value, char_start=e.char_start, char_end=e.char_end)
                for e in find_entities(given, language)
            ]
            if style == "v3":  # the finder reads dates day first, and the end of a card number as a count
                spans = [_in_order(s, given, language, date_order) for s in spans]
                ends = {m.span(1) for m in shorthand.LAST_DIGITS.finditer(given)}
                spans = [
                    s.model_copy(update={"kind": SpanKind.code}) if (s.char_start, s.char_end) in ends else s
                    for s in spans
                ]
            utterance = Utterance(id=uid, language=language, text=given, spans=spans)
            if not spans:
                typer.echo("warning: no amount, date, time, number or code found; only the signal is checked")
            if style == "v3":  # its values come from the text: a bare 10:15 may be morning or night
                given_options["part_of_day"] = "text"
        speaker = get_provider(provider)
        context = ListenerContext(channel=channel, repeat_requests=repeats, slow_pace=slow_pace)
        if style == "v3":
            # `slow_pace` is the loop's way to start at level 1, where the style is; it changes no words. A
            # value said twice in a short sentence can pass three times the plain length, the usual top cap.
            cap = context.max_length_ratio_repeat * (2 if repeat else 1)
            context = context.model_copy(update={
                "slow_pace": slow_pace or not repeats,
                "max_length_ratio": cap, "max_length_ratio_repeat": cap,
            })  # fmt: skip
        result = adapt(
            utterance, context, style=style, style_options=given_options or None,
            provider=speaker.name, model=model or speaker.models[0], voice=voice, caps=load_capabilities(),
            recogniser=_recogniser(recogniser), out_dir=out,
        )
        folder = out / utterance.id
        _write_json(folder / "trace.json", result.trace.model_dump_json(indent=2))
        if result.audio_path is None:
            errors = "; ".join(a.error for a in result.trace.attempts if a.error)
            raise RuntimeError(f"no audio: {errors or 'every attempt failed'} (see {folder / 'trace.json'})")
        _write_json(folder / "scorecard.json", result.scorecard.model_dump_json(indent=2))

        card, trace = result.scorecard, result.trace
        chosen = trace.attempts[trace.chosen]
        simulated = " (SIMULATED recogniser: says nothing about intelligibility)" if card.simulated else ""
        typer.echo(f"attempts: {len(trace.attempts)}; chose {trace.chosen} (level {int(chosen.plan.level)}); "
                   f"stopped: {trace.stop_reason}; passed: {card.passed}{simulated}")
        for score in card.spans:
            value = utterance.spans[score.span_index].value
            heard = {True: "heard", False: "missed", None: "not checked"}[score.correct]
            typer.echo(f"  {score.kind} {value}: {heard}")
        cost = sum(a.total_cost_inr for a in trace.attempts)
        typer.echo(f"cost: INR {cost:.3f} at list price")
        for path in (result.audio_path, folder / "scorecard.json", folder / "trace.json"):
            typer.echo(f"wrote {path}")


# ---------------------------------------------------------------- bench

bench = typer.Typer(no_args_is_help=True, help="The adaptive-delivery benchmark: run, export, score, report.")
app.add_typer(bench, name="bench")

RunDirArg = Annotated[Path, typer.Argument(help="The run folder.")]


def _recogniser(spec: str, judge: bool = False) -> Any:
    """`mock`, or vendor[:model] over natspeak.stt."""
    if spec == "mock":
        from .adapt.sim import MockRecogniser

        mock = MockRecogniser("mock-judge" if judge else "mock", seed=1 if judge else 0)
        if judge:
            mock.model = "simulated-judge"
        return mock
    from .adapt.recognisers import stt_recogniser

    vendor, _, model = spec.partition(":")
    return stt_recogniser(vendor, model or None)


def _bench_items(
    languages: Any, n: int | None, dev: bool, data: Path | None, only: list[str] | None = None
) -> list[Any]:
    from .adapt.bench_run import load_lines
    from .bench.data import generate, load

    if dev and data:
        raise ValueError("--dev makes its own sentences: leave out --data")
    items = []
    for name in languages:
        found = load_lines(data, name) if data else generate(name, n or 6, seed=1000) if dev else load(name)
        items += [u for u in found if u.id in only] if only else found[:n] if n else found
    if only and (missing := set(only) - {u.id for u in items}):
        raise ValueError(f"no such line: {', '.join(sorted(missing))}")
    return items


def _line_voices(given: list[str] | None) -> dict[str, list[str]]:
    """`hi-IN=a,b,c,d`: the names of voice slots 1, 2, 3, 4."""
    out = {}
    for text in given or []:
        language, _, names = text.partition("=")
        voices = [v.strip() for v in names.split(",")]
        if not language or not all(voices) or language in out:
            raise ValueError(f"--line-voice is LANGUAGE=name,name,..., once a language, not {text!r}")
        out[language] = voices
    return out


@bench.command("run")
def bench_run(
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("out/bench"),
    vendor: Annotated[list[str] | None, typer.Option(help="provider[:model[:voice]]; repeat.")] = None,
    language: Annotated[list[str] | None, typer.Option("--language", "-l", help="Repeatable.")] = None,
    n: Annotated[int | None, typer.Option(help="Utterances per language; default all, 30.")] = None,
    dev: Annotated[bool, typer.Option("--dev", help="Generated dev sentences, not the test set.")] = False,
    condition: Annotated[list[str] | None, typer.Option(help="Repeat; default all six.")] = None,
    channel: Annotated[
        list[str] | None,
        typer.Option(help="Repeat; default wideband, phone, phone_noisy. Also phone_bad and phone_quiet."),
    ] = None,
    loop_recogniser: Annotated[str, typer.Option(help="mock or vendor[:model]")] = "mock",
    scorer: Annotated[str, typer.Option(help="none (score later), mock or vendor[:model]")] = "none",
    max_attempts: Annotated[int, typer.Option()] = 5,
    max_cost: Annotated[
        float, typer.Option(help="INR per utterance for adaptive and redraw, at list price.")
    ] = 2.0,
    redraw_level: Annotated[int, typer.Option(help="Best open-loop level on the dev set.")] = 1,
    synth_channel: Annotated[
        str | None, typer.Option(help="Channel the audio is made for; default phone_noisy if run.")
    ] = None,
    retry_errors: Annotated[bool, typer.Option(help="Redo conditions that gave no audio.")] = False,
    keep_failures: Annotated[bool, typer.Option(help="Record cache misses, caps, STT errors.")] = False,
    adaptive_start: Annotated[
        int, typer.Option(help="Level adaptive first puts to its recogniser: 0 (as written) or 1.")
    ] = 0,
    length_cap: Annotated[
        float | None, typer.Option(help="Longest audio, in times level 0, before a gate fails; default 1.6.")
    ] = None,
    text_only: Annotated[bool, typer.Option(help="No pace, stitching or warp, ever.")] = False,
    when_no_rephrase: Annotated[
        str, typer.Option(help="adaptive with no other plan for what failed: stop, or redraw the last one.")
    ] = "stop",
    data: Annotated[
        Path | None, typer.Option(help="A folder of lines, such as data/evalset; default data/bench.")
    ] = None,
    line: Annotated[list[str] | None, typer.Option(help="Only the line with this id; repeat.")] = None,
    style: Annotated[str, typer.Option(help="Wording of level 1 and above: v1, v2 or v3.")] = "v1",
    line_voice: Annotated[
        list[str] | None, typer.Option(help="hi-IN=a,b,c,d: the voices for the lines' voice:N tags; repeat.")
    ] = None,
    line_speed: Annotated[
        bool, typer.Option("--line-speed", help="The vendor speed in each line's pace:X tag; level0, level1.")
    ] = False,
    yes: YesOpt = False,
) -> None:
    """Make the audio for every condition and channel. Rerun to continue where it stopped."""
    with _friendly(), _waiver(yes):
        from .adapt.bench_run import line_condition, run_bench, vendor_ref
        from .adapt.models import Budget, Channel, Condition, Level
        from .bench.data import DATA_DIR, LANGUAGES

        run_bench(
            _bench_items(language or LANGUAGES, n, dev, data, line),
            [vendor_ref(v) for v in vendor or ["synthetic"]],
            [line_condition(c) for c in channel] if channel else list(Channel),
            [Condition(c) for c in condition] if condition else list(Condition),
            _recogniser(loop_recogniser), None if scorer == "none" else _recogniser(scorer, judge=True), out,
            "dev" if dev else "test", budget=Budget(max_attempts=max_attempts, max_cost_inr=max_cost),
            redraw_level=Level(redraw_level), retry_errors=retry_errors, keep_failures=keep_failures,
            adaptive_start=Level(adaptive_start), length_cap=length_cap, text_only=text_only,
            when_no_rephrase=when_no_rephrase, style=style, data=data or DATA_DIR,
            line_voices=_line_voices(line_voice), line_speeds=line_speed,
            synth_channel=Channel(synth_channel) if synth_channel else None,
            progress=typer.echo,
        )
        typer.echo(f"wrote {out / 'rows.jsonl'}")


@bench.command("ceiling")
def bench_ceiling(
    vendor: Annotated[str, typer.Option(help="provider[:model[:voice]]")],
    n: Annotated[int | None, typer.Option(help="Utterances per language; default all, 30.")] = None,
    dev: Annotated[bool, typer.Option("--dev")] = False,
    condition: Annotated[list[str] | None, typer.Option(help="Repeat; default all six.")] = None,
    max_attempts: Annotated[int, typer.Option()] = 5,
    redraw_level: Annotated[int, typer.Option()] = 1,
    synth_channel: Annotated[str, typer.Option()] = "phone_noisy",
    loop_recogniser: Annotated[str, typer.Option(help="vendor[:model] priced for the loop")] = "sarvam",
    adaptive_start: Annotated[int, typer.Option(help="As in `bench run`.")] = 0,
    data: Annotated[
        Path | None, typer.Option(help="A folder of lines, such as data/evalset; default data/bench.")
    ] = None,
    line: Annotated[list[str] | None, typer.Option(help="Only the line with this id; repeat.")] = None,
    style: Annotated[str, typer.Option(help="Wording of level 1 and above: v1, v2 or v3.")] = "v1",
) -> None:
    """The most a `bench run` with these options can bill, at list price. Makes no call."""
    with _friendly():
        from .adapt.bench_run import ceiling, vendor_ref
        from .adapt.models import Channel, Condition, Level
        from .bench.data import LANGUAGES
        from .cost.guard import estimate_inr
        from .stt.registry import get_transcriber

        items = _bench_items(LANGUAGES, n, dev, data, line)
        ref = vendor_ref(vendor)
        conditions = [Condition(c) for c in condition] if condition else list(Condition)
        top = ceiling(
            items, ref, conditions, max_attempts=max_attempts, redraw_level=Level(redraw_level),
            synth_channel=Channel(synth_channel), adaptive_start=Level(adaptive_start), style=style,
        )
        speech = estimate_inr(ref.provider, ref.model, int(top["chars"]))
        listen = 0.0
        if top["stt_calls"]:
            judge = get_transcriber(loop_recogniser.partition(":")[0])
            listen = judge.estimate_cost(top["stt_seconds"])
        typer.echo(f"utterances: {len(items)}")
        typer.echo(f"speech: {int(top['chars'])} characters, INR {speech:.2f}")
        typer.echo(f"loop speech-to-text: {int(top['stt_calls'])} clips, "
                   f"{top['stt_seconds'] / 60:.0f} audio minutes, INR {listen:.2f}")
        typer.echo(f"ceiling: INR {speech + listen:.2f}")


@bench.command("export")
def bench_export(
    run_dir: RunDirArg,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Default: <run>/judge")] = None,
) -> None:
    """Write the channel-simulated WAVs and a manifest for the Kaggle judge."""
    with _friendly():
        from .adapt.bench_run import export_for_judge

        out = out or run_dir / "judge"
        manifest = export_for_judge(run_dir, out)
        typer.echo(f"wrote {manifest}")
        typer.echo(f"next: python3 scripts/kaggle_run.py judge --audio-dir {out} --manifest {manifest} "
                   f"--out {run_dir / 'transcripts.jsonl'}")


@bench.command("score")
def bench_score(
    run_dir: RunDirArg,
    transcripts: Annotated[Path | None, typer.Option(help="The judge's {id, model, text} lines.")] = None,
    scorer_name: Annotated[str, typer.Option(help="Name recorded for --transcripts.")] = "kaggle-judge",
    model: Annotated[
        str | None, typer.Option(help="With --transcripts: which engine's lines, e.g. whisper or indic.")
    ] = None,
    recogniser: Annotated[str | None, typer.Option(help="Or score live: mock or vendor[:model].")] = None,
    strict_match: Annotated[
        bool, typer.Option(help="With --transcripts: a time needs its half of the day, a date its month.")
    ] = False,
    yes: YesOpt = False,
) -> None:
    """Score the rows, from a judge's transcripts or with a recogniser."""
    with _friendly(), _waiver(yes):
        from .adapt.bench_run import score_from_transcripts, score_live

        if (transcripts is None) == (recogniser is None):
            raise ValueError("give exactly one of --transcripts and --recogniser")
        if strict_match and transcripts is None:
            raise ValueError("--strict-match goes with --transcripts")
        if transcripts is not None:
            filled, left = score_from_transcripts(run_dir, transcripts, scorer_name, model, strict_match)
        else:
            filled, left = score_live(run_dir, _recogniser(recogniser, judge=True), progress=typer.echo)
        typer.echo(f"scored {filled} rows; {left} still unscored")


@bench.command("panel")
def bench_panel(
    run_dir: RunDirArg,
    judge: Annotated[list[Path], typer.Option(help="A copy of the run scored by one recogniser; repeat.")],
) -> None:
    """Score the run by a majority of recognisers. A tie, or a missing answer, counts as not heard."""
    with _friendly():
        from .adapt.bench_run import score_panel

        for what, n in score_panel(run_dir, judge).items():
            typer.echo(f"{what}: {n}")


@bench.command("report")
def bench_report(
    run_dir: RunDirArg,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Default: <run>/report")] = None,
    probe_dir: Annotated[Path | None, typer.Option(help="A probe run, for the friction verdicts.")] = None,
    allow_unscored: Annotated[bool, typer.Option(help="Count unscored rows as wrong.")] = False,
    language: Annotated[
        list[str] | None, typer.Option("--language", "-l", help="Report only these; repeatable.")
    ] = None,
) -> None:
    """Write report.md, its CSVs and friction.md."""
    with _friendly():
        from .adapt.report import write_friction, write_report

        out = out or run_dir / "report"
        typer.echo(f"wrote {write_report(run_dir, out, allow_unscored, language)}")
        typer.echo(f"wrote {write_friction(run_dir, out / 'friction.md', probe_dir=probe_dir)}")


if __name__ == "__main__":
    app()
