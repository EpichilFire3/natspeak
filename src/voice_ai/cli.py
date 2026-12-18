"""Command line: `pkit`. Other modules load inside each command, so `pkit doctor` works without them."""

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
    help="Prosody toolkit for Hindi and Marathi text-to-speech.",
)

LanguageOpt = Annotated[str, typer.Option("--language", "-l", help="hi-IN, mr-IN or en-IN")]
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
    for name, fix in _BINARIES.items():
        found = shutil.which(name)
        line("ok" if found else "missing", f"{name} (optional)", found or "", "" if found else fix)

    try:
        s = get_settings()
    except ValueError as e:
        line("FAIL", "settings", str(e), "correct the value in .env; see .env.example")
        raise typer.Exit(1) from None
    for name, value in (("SARVAM_API_KEY", s.sarvam_api_key), ("ELEVENLABS_API_KEY", s.elevenlabs_api_key)):
        line("ok" if value else "missing", name, "present" if value else "absent",
             "" if value else f"add {name} to .env (only live calls need it)")
    creds = s.google_application_credentials
    good = bool(creds and creds.is_file())
    line("ok" if good else "missing", "GOOGLE_APPLICATION_CREDENTIALS",
         "present" if good else "set, but the file does not exist" if creds else "absent",
         "" if good else "set it in .env to a service-account JSON file (only Chirp needs it)")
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
            typer.echo(f"{speaker.name} returned no timings; use `pkit align`")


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

def _charge_stt(audio: Path) -> None:
    """Saaras is a paid call with no cache: refuse it in replay mode, check the caps, and log the cost."""
    from .audio import read_wav
    from .cost.guard import CostGuard, load_prices

    settings = get_settings()
    if settings.kit_cache_mode == "replay":
        raise RuntimeError("saaras is a paid call; set KIT_CACHE_MODE=live, or try --aligner segmenter")
    if settings.sarvam_api_key is None:
        raise RuntimeError("the saaras aligner needs SARVAM_API_KEY in .env")
    data, sr = read_wav(audio)
    price = load_prices()["speech_to_text"]["sarvam_stt"]
    cost = len(data) / sr / 3600 * price["price"] / price["per_hours"]
    guard = CostGuard.from_settings()
    guard.reserve("sarvam_stt", "saaras:v4", 0, cost)  # never settled: the call may be billed either way


@app.command()
def align(
    audio: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    text: Annotated[str, typer.Option("--text", "-t", help="The spoken text, or a text file.")],
    language: LanguageOpt = "hi-IN",
    aligner: Annotated[str, typer.Option(help="segmenter (offline), or saaras (a paid call)")] = "segmenter",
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
        if aligner == "saaras":
            _charge_stt(audio)
        timing = get_aligner(aligner).align(audio, spoken, language)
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
    """Write the audio, its timing, and the join times that `pkit check` reads."""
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
def sing() -> None:
    """Not built yet: lyrics plus MIDI to stylised singing."""
    typer.echo("error: singing is not built yet; it is planned for Phase 4", err=True)
    raise typer.Exit(2)


if __name__ == "__main__":
    app()
