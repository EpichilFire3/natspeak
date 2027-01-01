# natspeak: critical values said clearly on phone calls

A Python kit that makes text-to-speech say critical values correctly on phone calls.
Critical values are amounts, dates, times, phone numbers, codes, names, addresses and quantities.
It covers Hindi, Marathi, Gujarati and Indian English, and it works with Sarvam and ElevenLabs.
It writes each value as words before the text goes to the vendor. It can also read the audio back and retry a missed value.
An evaluation in the same repo measures whether the wording helps. The project started on 18 December as a prosody kit (pauses, emphasis, speed), and that code is still here.
The Python package and the command are both `natspeak`.
`cache/` (every paid vendor answer) and most of `out/` (results and audio) are not in the repo, apart from the result records this file names. So a fresh clone cannot replay the paid benchmark runs or score their raw answers again.
The git history before 29 December 2026 was rebuilt afterwards from the project's snapshots: until then the work had no git. A rebuilt commit carries the dates of the files in it and a `Backdated-entry:` trailer. The issues for that work are backdated entries too, labelled `retro`. The working logs and the listening pages are not in the repo. This README, the public page and some documents enter the history only in their form of 29 December, so commit dates do not show when a plan was written. Notes about who did what were reworded afterwards in old versions of some files. The snapshots do; they are not in the repo.

## Result, 29 December 2026

The question: does natural speech, the kit's wording, get more values across a phone line than the text as written?

- **The set.** 672 invented call lines, 168 a language, with 1,600 values in them (`data/evalset/`).
- **The two versions.** Each line was spoken twice: as written, with digits and symbols, and in natural speech (style v3, `docs/natural-speech.md`).
- **The score.** Each clip went through a simulated phone line. A value is "heard" when at least two of three speech recognisers write it correctly. The recognisers are Whisper large-v3, Gemini Flash-Lite and IndicConformer, with Voxtral in place of IndicConformer in English.
- **The rule.** The measure is the share of values with digits that were not heard. A version is better if the 95% interval of the difference leaves out zero. The measure, the rule and the spending limit were fixed before the run (`docs/eval-plan.md`).

All counts are measured, one take a clip.

| Voice | Values with digits | Not heard, as written | Not heard, natural speech | Difference, points |
| --- | --- | --- | --- | --- |
| Sarvam `bulbul:v4-flash`, four voices, three speeds, 168 lines a language | 1,200 | 14.6% (175) | 7.8% (94) | **-6.8 [-9.2, -4.5]: natural speech is better** |
| ElevenLabs `eleven_v4`, one voice, 42 lines a language | 299 | 6.7% (20) | 7.0% (21) | +0.3 [-3.6, +4.1]: no difference |

**What it means.** On Sarvam's current model, natural speech roughly halved the values that did not get through. On ElevenLabs' current model the small side run showed no difference. That run could only have shown a change of about 8 points.
By Whisper alone, natural speech did worse on `eleven_v4`: 16.7% (50 of 299) of values were not heard as written against 21.7% (65 of 299), +5.0 points [+0.3, +10.0]. The panel of three shows no difference.

On the Sarvam run:

- **Times, dates and phone numbers gained.** Times: 29.5% missed as written, 8.0% in natural speech. Dates: 17.0% and 7.5%. Phone numbers: 12.5% and 5.5%. Each is 200 values.
- **Amounts, quantities and codes showed no difference.** Amounts 9.0% and 11.5%, quantities 7.0% and 7.0%, codes 12.5% and 7.5% (the interval touches zero).
- **About half of the gain is from clock times.** As written, the voice dropped AM and PM and read `19:20` as "seven twenty": 51 of 56 such times were missed, against 7 in natural speech. Without them the gain is -3.2 points [-5.5, -1.0] on 1,144 values (exploratory).
- **All four languages gained.** Gujarati had the most misses in both versions: 26.3% and 16.7% of 300 values.
- **Names and addresses did not change**: 23.0% and 24.8% of 400 values, no difference. Natural speech does not rewrite them.
- **Odd readings went away.** Of the values that were heard, "point" was said in rupee amounts in 34 of 45 as written and 1 of 49 in natural speech. The clock word was said twice in 47 of 72 times and 0 of 108. English "rupees" was said in Hindi, Marathi and Gujarati in 44 of 132 amounts and 0 of 127.
- **The price is length.** A line in natural speech takes 1.41 times as long (median, 672 lines) and has twice the words.
- **At speed 0.7 there was no gain** (13.4% and 12.7% of 291 values). At 1.0 and 1.3 there was.
- **On a bad phone line no gain was shown.** With street noise and lost packets, each of the two free recognisers alone missed about as many values in both versions (Whisper 46.2% and 43.2% of 1,200; IndicConformer 29.4% and 25.9% of 900; both within noise). On clean audio IndicConformer alone shows the largest gain, 17.4% against 5.0%. The paid recognisers did not hear these two lines, so there is no panel result for them.

Full results: `out/bench/evalset-v4flash/RESULT.md` and `out/bench/evalset-eleven-v4/RESULT.md`. Every table: `out/bench/evalset-v4flash-phone/report/measures.md`.

## Earlier benchmark, 24 December 2026

This tested the kit's first wording (style v1) and a read-back check, on 120 lines and four models. Natural speech replaced that wording on 28 December.
Each cell counts the values heard right on a simulated clean phone line, by at least two of three recognisers.

| Voice | Sample | Text as written | Values as words | As words, plus read-back and retry | Read-back version against text as written |
| --- | --- | --- | --- | --- | --- |
| Sarvam `bulbul:v4-flash` (newer) | 120 lines, 294 values | 266 (90.5%) | 259 (88.1%) | 261 (88.8%) | no difference, -1.7 points [-5.8, +2.4] |
| ElevenLabs `eleven_v4` (newer) | 120 lines, 294 values | 275 (93.5%) | 281 (95.6%) | 278 (94.6%) | no difference, +1.0 [-2.0, +4.1] |
| Sarvam `bulbul:v3` (older) | 120 lines, 294 values | 236 (80.3%) | 247 (84.0%) | 253 (86.1%) | gain, +5.8 [+1.4, +10.1]; weak, see below |
| ElevenLabs `eleven_v3` (older) | 40 lines, 100 values | 53 (53%) | 94 (94%) | 94 (94%) | gain, +41.0 [+30.8, +51.5] |


- On the two newer models the first wording made no measurable difference. Those runs could detect about 9 points on `bulbul:v4-flash` and 6 on `eleven_v4`.
- The gain on `bulbul:v3` is weak: with Whisper left out it is "no difference" (p 0.31).
- The read-back showed no measurable gain on any of the four, against drawing the same rewritten text again.
- Rewriting removed odd readings on every model that had them. `bulbul:v4-flash` said paise as a decimal in 16 of 16 amounts, and `eleven_v4` said the clock word twice in 19 of 23 times. Rewritten: 0 (exploratory, from transcripts).

By language and kind: `out/bench/all-runs-phone.md`. Each run's limits: its own `report/report.md`.

## Listening pilot

One person listened to clips casually. It showed where to look (speed, pauses, grouping, wording) and led to natural speech; it is not counted in any result.

## Limits

What these results do not show. The public page (`site/github-page/`) only points here.

**The evaluation of 29 December**

- **Recognisers are not callers.** No person listened to a clip of this run, and the recognisers' own mistakes are in every count. In an earlier check, two of three still missed 10 of 135 values on clean audio that were said correctly, as far as a fourth recogniser can tell. They are weakest in Marathi and Gujarati.
- **One recogniser alone shows no difference.** Whisper alone: 28.8% and 28.3%. It misspells Indian number words, and natural speech has more of them. Gemini, IndicConformer and Voxtral alone each show a gain.
- **Many misses are thin votes.** 85 of the 94 misses in natural speech were written correctly by one recogniser.
- **The gain is shown on a clean phone line only.** On the bad phone line, the two recognisers that heard it showed no difference.
- **The headline rests on one vendor's model.** The second vendor got a quarter of the lines and one voice, and showed no difference.
- **No real calls.** The phone line was simulated, the lines and values are invented, and nothing was streamed.
- **One voice on ElevenLabs, one take a clip everywhere.** The same request gives different audio each time. The ElevenLabs voice was the example in its API reference, not one chosen for Indian languages.
- **The scorer has known gaps.** English "nineteen fifty" is written "1950" by the recognisers and refused (6 values, against as written). IndicConformer loses the start of long clips, which counts against natural speech at speed 0.7.
- The delivery levers (slowed values, set pauses) have not been benchmarked. Whether saying a phone number or code twice helps, and whether "dash" helps, has not been tested apart.
- Whether natural speech sounds natural to a caller has not been tested.
- No second native speaker reviewed the word lists: the words sent, and the spellings the strict matcher accepts. Nobody fluent has read the 672 lines.
- The run was made on 29 December 2026. Vendors change their models, and a fault named here may be gone.

**The listening pilot**

- The listening was casual, by one person who is not independent of the project. It is a pilot and is not counted.
- Nobody has listened to a clip of the 29 December evaluation, or to the newest rules (half words in amounts below one lakh, and ranges).

**Small probes, not measurements.** These show that a fault happens, not how often:

- AM and PM dropped, and code digits said in English: 6 short sentences on each Sarvam model.
- English slash dates read month first on `eleven_v4`: 6 dates in short sentences and 6 in call lines.
- Four-digit codes said as one number: 2 of 3 new codes. An earlier code was read right in 4 of 4 tests.
- Paise, lakh and crore, clock words and dates with no month named: 3 to 23 values of each kind on each model, counted from transcripts.
- `speed` had no effect on ElevenLabs: 8 clips a setting. `pace` works on Sarvam: 16 clips a setting. Pause lengths: 1 to 3 sentences for each case.
- The switches `enable_preprocessing` and `apply_text_normalization` fixed nothing: 10 misread items on `eleven_v4`, 16 readings on `bulbul:v4-flash`, 48 readings and 19 call lines on `bulbul:v3`.

**The earlier benchmark**

- 40 of the 120 test lines were used in a pilot before the design was fixed. The matcher was corrected after the `bulbul:v3` clips were made and before any was scored.
- `eleven_v3` got 40 lines only, 23 to 28 values a language.
- The 16 pairs on the public page were chosen because the difference is easy to hear. Each transcript there is one reading by one recogniser, and it can be wrong.

**The audio in the repo**

- The licence does not cover the speech clips in `site/github-page/` and `data/probe/examples/`. They are synthetic speech, made through the paid APIs of Sarvam and ElevenLabs from invented lines, and the vendors' terms apply to them. They are here as a small sample for research and demonstration. Do not reuse, redistribute or sell them, and do not use them to train or build a model (`docs/licences.md`). We will take a clip down if its vendor asks.

## Look at the evidence

How each kind of value is said (natural speech, style v3, the default): `docs/natural-speech.md`. Its tests are in `tests/text/test_natural_speech.py`.

1. `site/github-page/index.html`: the public page. It opens from the file system. It has six tabs: Overview, Before/After, Numbers, Friction, Natural speech, Decisions. It shows highlights only; the limits are in this file. It plays 16 pairs, 14 on `bulbul:v4-flash` and 2 on `eleven_v4`. The pairs were chosen because the difference is easy to hear, so they are examples and not a rate.
2. `out/bench/evalset-v4flash/RESULT.md` and `out/bench/evalset-eleven-v4/RESULT.md`: the evaluation of 29 December. The plan it followed: `docs/eval-plan.md`.
3. `out/bench/all-runs-phone.md`: the four earlier runs (24 December, style v1) by language and kind. Each run's limits are in its own `report/report.md`, for example `out/bench/test-sarvam-v4flash/report/report.md`.

The page is built by `scripts/build_github_page.py`. Rebuilding it needs records under `out/` that are not in the repo, so a fresh clone cannot rebuild it.

## Quick start, at no cost

For Linux or macOS. You need [uv](https://docs.astral.sh/uv/). These commands were checked against the code, but not run in a fresh clone.

`KIT_CACHE_MODE=replay` means cached answers only, and it is the default. A missing vendor answer is an error, never a paid call.
The test voice (`synthetic`) and the simulated recogniser (`mock`) run on your machine. They need no key and no cache.

```bash
make setup                                                  # first time: Python 3.11 and the packages (downloads)
uv run --no-sync natspeak doctor                            # check the setup
KIT_CACHE_MODE=replay uv run --no-sync natspeak say hi-b01  # test voice, simulated recogniser; writes out/say/
KIT_CACHE_MODE=replay uv run --no-sync python scripts/e2e.py  # end-to-end code check; writes out/e2e/
```

The test voice and the simulated recogniser show that the code runs. They say nothing about how a real voice sounds or what a caller hears.

`natspeak say` uses natural speech (style v3) and says every phone number and code twice. `--no-repeat` turns the second saying off.
`--style v1` or `v2` gives the older wordings. For v3 there are also `--number-system` (lakh or million, English), `--date-order` (DMY, MDY, YMD) and `--clock` (numbers, or "quarter past").

Lint and tests:

```bash
uv run --no-sync ruff check .
KIT_CACHE_MODE=replay uv run --no-sync pytest -m "not neural and not live"
```

- The marker `live` calls a real vendor and needs keys. The marker `neural` needs the `neural` extra and a 1.2 GB model download. The command leaves both out.
- Some tests are skipped without `ffmpeg` or `node`.
- Tests that call the vendor code use their own temporary caches, so they do not need `cache/`.
- Some tests read records under `out/` that are not in the repo. Some of them skip and others fail or stop at collection. We have not counted them in a fresh clone.
- A full run writes about 1 GB of temporary audio.

The paid benchmark runs cannot be replayed from a fresh clone, because they need `cache/`.

## Map of the repo

| Path | What is in it |
| --- | --- |
| `src/natspeak/adapt/` | The layer: choose the wording, make the audio, read it back, retry; also the benchmark runner and report |
| `src/natspeak/text/` | Numbers to words in four languages, and the matcher that decides whether a value was heard |
| `src/natspeak/` (the rest) | Vendor adapters, speech-to-text, cache, spend caps, phone-line simulator, timing, audio edits, a singing demo |
| `config/` | Prices, delivery targets, vendor capabilities, probe plan |
| `data/` | The 672 evaluation lines (`evalset/`), the 120 earlier test lines (`bench/`), vendor probe (`probe/`), human reading norms (`norms/`) |
| `out/bench/` | Result records. Most of the rest of `out/` is not in the repo |
| `site/github-page/` | The public page and its clips |
| `scripts/`, `kaggle/`, `tests/` | Command-line jobs, GPU jobs, tests |
| `docs/` | Design, natural speech, evaluation plan, runbook, friction log, recognisers, vendor notes, licences |
| `LICENSE` | GPL-3.0 |

## Where to read next

- [docs/natural-speech.md](docs/natural-speech.md): the wording rules.
- [docs/friction.md](docs/friction.md): what the speech APIs make hard.
- [docs/judges.md](docs/judges.md): the recognisers that score, and how far to trust them.
- [docs/adapt-design.md](docs/adapt-design.md): how the layer works. [docs/adapt-runbook.md](docs/adapt-runbook.md): paid runs.

## Licence

GPL-3.0-or-later, see `LICENSE`. The vendor-generated speech clips are not covered (see Limits). The clips under `data/eval/` come from FLEURS and CMU ARCTIC, under their own terms (`docs/licences.md`).
