# Architecture

## What this repo is

natspeak makes the critical values in a phone call (amounts, dates, times, phone numbers, codes) easier to hear
correctly, in Hindi, Marathi, Gujarati and Indian English. It has two layers. The kit takes speech from a
text-to-speech vendor, finds where each word and syllable falls, changes pauses, rate and pitch on the finished
audio, and checks the result. The adaptive layer decides how a value is worded and delivered, has speech
recognisers read the clip back, and tries again when a value was not heard. Around both sit a benchmark, an
evaluation and a public page, all built from stored records. Everything runs on a CPU, and vendor answers are
cached, so the tests and the stored results replay with no network.

## Codemap

The kit, as data flows through it:

```mermaid
flowchart LR
  M["Marked-up text"] --> P["warp.markup<br/>plain text + tags"]
  P -->|plain text| C{"cache<br/>replay / record / live"}
  C <--> V["providers<br/>Sarvam, ElevenLabs,<br/>espeak, synthetic"]
  C -->|WAV| T["timing<br/>words, syllables, nuclei"]
  P -->|plain text| T
  C -->|WAV| W["warp.apply<br/>WORLD or PSOLA"]
  T --> W
  P -->|tags| W
  W --> Q["quality<br/>clicks, loudness, accuracy"]
  C -->|WAV| A["analysis probe<br/>capabilities.json, charts"]
  G["cost guard"] -.-> C
```

The adaptive layer sits on top: `text` finds the critical values and words them, `adapt.policy` makes a plan,
`adapt.realise` turns it into audio through the kit, `channel` degrades the clip like a phone line, `stt` reads it
back, `adapt.checks` says whether each value was heard, and `adapt.loop` escalates only after a failed check.

Modules under `src/natspeak/`:

- `contracts/`: the kit's shared data shapes and protocols, and the `Utterance` and its critical spans. Other
  shared shapes live with their module: the adaptive layer's in `adapt/models.py`, `Transcript` and `Transcriber`
  in `stt/base.py`, `BenchItem` in `bench/data.py`, `Form` and `Options` in `text/`. `INTERFACES.md` lists the
  functions and `CONTRACT_CHANGES.md` logs the versions of `contracts/`.
- `providers/`: text-to-speech adapters behind `registry.get_provider`: Sarvam, ElevenLabs, espeak-ng, a mock
  that returns saved clips, and a synthetic voice.
- `stt/`: speech-to-text adapters behind `registry.get_transcriber`: Sarvam, Whisper on Groq, Gemini, a mock.
- `cache/` and `cost/`: the content-addressed store of vendor answers, and prices, estimates and spend caps over
  the ledger.
- `text/`: the language rules. Tokens, aksharas, schwa deletion and syllable counts; reading numbers, dates,
  money and phone numbers as words; finding critical values and matching them in a transcript (`entities.py`);
  spoken forms (`spoken.py`); natural speech (`style_v3.py`, with `ranges.py` and `shorthand.py`; `style_v2.py`
  is the older rule set); phrase breaks; the sentence test set.
- `timing/`: aligners that place every word and syllable in the audio, and TextGrid files.
- `warp/`: the prosody markup, and the WORLD and PSOLA backends that apply it.
- `quality/`: click, loudness and accuracy checks, and the folder report.
- `analysis/`: acoustic measures of a clip or a span, the vendor parameter probe, the measures of a finished
  benchmark run, and charts.
- `channel/`: the phone-line simulator and its generated noises.
- `adapt/`: plan, realise, check, loop; delivery targets, vendor capabilities, the friction log; the benchmark
  runner and its report with the statistics.
- `bench/`: benchmark utterances and their sentence templates.
- `sing/`: a small speech-to-singing demo that reuses timing, warp and quality.
- `cli.py`, `config.py`, `audio.py`: the command line, settings, and WAV input and output.

Outside the package:

- `scripts/`: builders, scorers and probes run by hand: the evaluation set, the public page, the listening and
  dictation pages, vendor probes, the judges, the end-to-end run.
- `kaggle/`: GPU kernels (smoke, norms, judge), pushed by `scripts/kaggle_run.py`.
- `config/`: prices, the probe plan, phrasing words, delivery targets and vendor capabilities.
- `data/`: the test set, benchmark lines, the evaluation set, probe records, human norms and delivery data.
- `out/bench/`: the result records the README names. The rest of `out/` is not tracked.
- `site/github-page/`: the public page and its clips, built by `scripts/build_github_page.py`.
- `tests/`: folders named after package modules (none for `cache/` or `cost/`), plus `evalset/`, `infra/`,
  `scripts/` and `site/`.

How the parts meet:

- **Cache.** A clip is keyed by a hash of provider, model, voice, text, language, parameters, format and adapter
  version.
- **Timing.** The aligners all return the same `Timing`: ElevenLabs' character times, Sarvam speech-to-text word
  times, an offline segmenter, and an optional neural aligner. The syllable rules in `text/` say how many vowels
  to expect.
- **Warp.** All tags become one time map and one pitch curve, so the audio is resynthesised once. Pauses are
  inserted afterwards as silence.
- **Quality.** The checks take plain arrays and target values, so singing reuses them with note pitches and
  onsets as targets.
- **Synthetic provider.** It builds speech-like audio from a script, so the exact time of every word, syllable
  and vowel is known. That gives the aligner, the probe and the warp a ground truth with no API key. Good scores
  on it show that the code is right, not that it does as well on a vendor's voice.

## Boundaries and entry points

- **Command line.** `natspeak` is the Typer app in `cli.py`: `doctor`, `synth`, `estimate`, `probe`, `align`,
  `warp`, `check`, `sing`, `say`, and `bench` with `run`, `ceiling`, `export`, `score`, `panel` and `report`.
- **Scripts.** Each file in `scripts/` is run on its own with `uv run python scripts/<name>.py`. The Makefile
  wraps setup, tests, lint, the end-to-end run and the schema export.
- **Vendors.** Sarvam (speech and speech-to-text), ElevenLabs, Groq and Gemini, over HTTP. Text and parameters go
  out to a speech vendor and audio and timings come back; audio goes to a recogniser and a transcript comes back.
  OpenRouter is a paid judge that `scripts/judge_openrouter.py` sends audio to. The package reads keys from `.env`
  through `config.Settings`; that script reads `OPENROUTER_API_KEY` from the environment or `.env` itself.
- **Kaggle.** Kernels in `kaggle/` run on Kaggle's GPU; their outputs come back as files.
- **Programs.** espeak-ng for the offline voice and ffmpeg for some codecs. Both are optional.
- **Files.** `cache/` holds vendor answers and the spend ledger. `out/` holds run outputs. Neither is tracked,
  apart from the records under `out/bench/`.

## Invariants

- A change to `contracts/` is logged in `CONTRACT_CHANGES.md` and the schemas are exported again. It does not hold
  every shared shape (see the Codemap).
- Private names cross modules, so search `src/`, `scripts/` and `tests/` for users before changing one. In the
  package:
  - `analysis/run_measures.py` uses those of `text/entities.py` and `adapt/report.py`.
  - Files in `text/` use those of `text/spoken.py`, `text/style_v3.py` and `text/style_v2.py`.
  - `analysis/spans.py`, `warp/apply.py`, `channel/sim.py` and `adapt/realise.py` use those of
    `analysis/measures.py`.
  - `timing/neural.py` and `sing/track.py` use those of `timing/aligners.py`.
  - `stt/base.py` uses one of `cache/store.py`.
  - `cache/store.py` replaces `_kept` and `_reads_kept` on the adapters from `providers/_http.py` and calls them
    before paying. It checks for `_reads_kept` with `hasattr`, so renaming either one breaks this with no error.
  - `providers/_http.py` is a private module, but `adapt/`, `cache/` and `stt/` import from it.
- Inside `src/natspeak/`, vendor calls are made only by `providers/` and `stt/`. One other thing downloads: with
  the neural extra installed, `timing/neural.py` fetches the MMS_FA weights (1.2 GB) on first use, in any cache
  mode, and `adapt/realise.py` picks that aligner for real vendors.
- In the default cache mode, `replay`, the package calls no vendor. A missing clip is an error that names its
  hash. The mode does not cover the weights download or the scripts below.
- The package's vendor calls go through the cache and the cost guard. A stored answer is not asked for again in
  `replay` or `record`; `live` always calls and replaces it. Some scripts call with their own HTTP client, outside
  both:
  - `scripts/pilot_headroom.py` (Sarvam, ElevenLabs, Groq): its own cache folder and caps, and it does not read
    `KIT_CACHE_MODE`.
  - `scripts/judge_openrouter.py` (OpenRouter): its own cache, ledger and USD cap. `--retry-failed` asks, and
    pays, again.
  - `scripts/check_keys.py`: tries each key with a small uncached call.
- Keys are `SecretStr`. No key is printed, logged or written to a record.
- `text/spoken.py` holds the main number tables, but it is not the only place with number words. A wording change
  has to check both sides, and search for the word itself, since these are the tables and not every pattern:
  - Saying a value: `text/style_v2.py` (halves and quarters), `text/style_v3.py` (fractions, English halves, joined
    hundreds, millions and above, decimals), `text/ranges.py` (English ordinals, and how both ends of a range are
    worded), `text/shorthand.py` (Indian-language ordinals), `text/normalize.py` (decimals) and `timing/neural.py`
    (English ordinals, for alignment).
  - Recognising one: `text/entities.py` (the spellings the read-back hears a value by; a new word missing there can
    score as not heard), `analysis/run_measures.py` (English digit words, lakh and crore), and the scale words in
    `text/style_v3.py`, `text/normalize.py`, `bench/data.py` and `scripts/score_dictation.py`.
- Cache keys, record names and environment names such as `KIT_CACHE_MODE` are not renamed: stored answers and
  results replay by them.
- The public page is built by `scripts/build_github_page.py`. Some of its figures are read from the stored
  records at build time; others are typed into the builder, such as "48 of 51" and "383 ms". A typed figure does
  not follow its record. `cite` only stops the build when a record no longer says a quoted string, and it skips a
  private record that is absent. After changing a record, check the page's text against it.
- Working audio is mono float32 in [-1, 1] at the source's own sample rate.
- Channel noise is generated from a seed. Nothing is sampled from a recording.
- `cli.py` imports most package modules inside each command. `natspeak doctor` still ends in a traceback when
  numpy or scipy cannot be imported: after reporting that, it imports `timing/neural.py`, which needs both.
- No test needs a key, the network or a model download unless it carries the `live` or `neural` marker.

## Vocabulary

- **Critical value, span.** A stretch of an utterance that must be heard exactly: an amount, a date, a time, a
  phone number, a code.
- **Natural speech.** The wording rules in `docs/natural-speech.md` (style v3): how a person would say a value.
- **As written.** The vendor reads the text as typed, with no rewording. Level 0 in the benchmark.
- **Level.** How far a plan goes: 0 the vendor's own reading, 1 text shaping, 2 vendor parameters, 3 warp.
- **Read-back.** A recogniser transcribes the clip and `text.entities.match` says whether the value is in it.
- **Panel.** Several recognisers reading the same clips.
- **Friction.** A plan wanted a control that the vendor does not usably offer. Logged, not hidden.
- **Channel.** A preset of the phone-line simulator, such as `phone` or `phone_noisy`.
- **Warp.** Changing pauses, rate or pitch on finished audio.
- **Probe.** The same texts sent with one vendor parameter changed at a time, then measured.
- **Akshara.** An orthographic syllable of Devanagari or Gujarati script.
- **Replay, record, live.** The cache modes: stored answers only, call on a miss, always call.

## Setup and CI

- Python 3.11 with uv. `make setup` installs, `make doctor` reports what is usable on this machine.
- Tests: `KIT_CACHE_MODE=replay uv run pytest -m "not neural and not live"`. The markers are `live`, `neural`
  and `ffmpeg`. `make e2e` runs the offline end-to-end script.
- Lint: `make lint` (`ruff check .`).
- After a contract change: `make schemas`.
- There is no CI service. The gate is the commit gate in `.pre-commit-config.yaml`: a secrets scan, large files,
  YAML and JSON syntax, the commit subject and the ticket trailer, and which branches may be pushed.
- Work lands on `development` through ticket branches. Nothing is committed on `main` directly.
