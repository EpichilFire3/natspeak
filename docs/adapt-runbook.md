# Adaptive delivery: runbook for the paid benchmark

> **Update, 2026-12-24.** Steps 2 to 4 below were run that day, with changes. The results are in
> `out/bench/test-*/report/report.md`. The ceilings and the "not run" statements in those steps describe the plan as it
> stood on the morning of 24 December. Step 4 ran on `eleven_v4` (120 lines) and `eleven_v3` (40 lines), text only, with
> `--when-no-rephrase redraw` and `--max-cost 6`.

Written 2026-12-24 after the free dev run. Money plan: [adapt-design.md](adapt-design.md), section 7. Steps 2 to 4
have **not** been run. The commands were exercised end to end with fake vendor answers (no network, segmenter in
place of the neural aligner, made-up judge transcripts). No real vendor, Kaggle judge or `MmsAligner` run is part
of that check.

All commands run from the repo root. Settings are given in the environment, which overrides `.env`, so `.env`
does not need editing.

## Money

Ceilings come from `uv run natspeak bench ceiling --synth-channel phone`, which builds every plan with the policy and
counts characters. It assumes an empty cache, every retry taken, the longest plan each time (every other spoken
form of a value included), and 10 characters a second for speech-to-text. Real spend should be well under. It is
at list price in `config/prices.yaml`. Recomputed 2026-12-24 after the loop changed to re-phrasing on a miss.

The caps below are running totals over the whole ledger (`cache/ledger.jsonl`, not in the repo), not per step. They
were set against our ledger at the time, so set your own from your total. A cap or a 401, 402, 403 or 429 stops the run
and records nothing for that condition. Check the total at any time:

```bash
uv run python -c "from natspeak.cost.guard import CostGuard; print(CostGuard.from_settings().totals())"
```

The design's `max_attempts=5` test run has a ceiling of **INR 728** (182,935 characters), more than we would spend.
So step 3 uses the design's own fallback: no level2 or level3, `max_attempts=3`.

| Step | What | Characters (ceiling) | INR ceiling (speech + loop speech-to-text) | `KIT_MAX_SPEND_INR` | Character cap |
| --- | --- | --- | --- | --- | --- |
| 2a | dev, 4 utterances, all six conditions | Sarvam 4,321 | 17.39 (12.96 + 4.43) | 145 | `KIT_MAX_CHARS_SARVAM=29000` |
| 2b | dev, 24 utterances, open loop | Sarvam 6,692 | 20.08 | 145 | 29000 |
| 3 | test, Bulbul v3, 120 utterances | Sarvam 96,368 | 396.39 (289.10 + 107.29) | 545 | 125500 |
| 4 | test, ElevenLabs, 32 utterances | ElevenLabs 27,230 | 237.32 (206.95 + 30.38) | 785 | `KIT_MAX_CHARS_ELEVENLABS=34000` |

The design's step 4 is 40 utterances: ceiling 33,760 characters and INR 294.77. Run 4, then 8, then 10 per language
and let the cap stop it.

## Before the paid run: what a miss does, and what gates

Both are in `config/adapt_targets.yaml` and fixed for one run folder. Decide them before step 3.

- `planning.on_readback_miss: rephrase` (default): a missed value is said another way. `slow`: the earlier
  reflex. Written in every trace and in the report.
- `planning.forced_aligner: false` (default): the neural aligner's weights are not on this machine. Sarvam returns
  no word times, so it is not warped, level3 is left out for it, its ladder stops at stitching, and its rate and
  pause checks are made on estimated times and **gate nothing**. So on Sarvam `adaptive` changes words on a miss
  and changes delivery only for a repeat request. Say this with any Sarvam result.
- `norms.pause_gates: true` (default, matters for ElevenLabs): with `--synth-channel phone` a missed pause at a
  value's edge fails an attempt. The pause's **length** is measured; that one belongs there is not. On the offline run at these
  settings (synthetic voice, **simulated**) 15 of 24 dev utterances spent all 3 attempts on delivery gates, and no
  value was ever re-phrased; with `false`, 20 of 24 passed at level 0 and only the English rate gate failed. Look
  at `traces.jsonl` after step 2a: if pauses alone are using up the attempts on real audio, set it to `false`.

## Step 1: the free offline dev run

```bash
KIT_CACHE_MODE=replay uv run --no-sync natspeak bench run -o out/bench/dev-synthetic-v2 --dev --n 6 \
  --channel phone_noisy --scorer mock
uv run natspeak bench report out/bench/dev-synthetic-v2
```

Synthetic voice, mock recogniser: **simulated**, a check of the code only. The mock's chance of breaking a value
does not depend on the words used, so it cannot reward a re-phrasing. Audio made for `phone_noisy` has no
measured target, so no rate or pause gates there.

## Before anything

```bash
uv run python scripts/check_keys.py       # sarvam, elevenlabs and kaggle must work
```

Check free memory and disk first. Run one `bench run` at a time. Start long runs in the background and keep the log.

**Disk.** A run folder keeps one 16-bit FLAC per utterance and condition: the 24-utterance offline run is 32 MB
(measured; it was 617 MB), so step 3 should be about 150 MB (estimate). `bench export` writes the channel copies,
about 250 MB for step 3 (estimate): delete `$RUN/judge` once the judges have answered. The vendor answers in
`cache/` (not in the repo) are the larger part and are never deleted: about 0.7 GB more after step 3 (estimate, float32 at 24 kHz).

## Step 2: dev set on Sarvam, to pick the open-loop level

2a is the three-item pilot (four, one per language) of the whole loop against the real vendor.

```bash
export KIT_CACHE_MODE=record KIT_MAX_SPEND_INR=145 KIT_MAX_CHARS_SARVAM=29000
D=out/bench/dev-sarvam
COMMON="--dev --vendor sarvam:bulbul:v3 --synth-channel phone --channel phone --channel phone_noisy \
  --channel wideband --loop-recogniser sarvam --max-attempts 3 --max-cost 3"

# 2a
uv run --no-sync natspeak bench run -o $D $COMMON --n 1
```

Before going on, look at `$D/traces.jsonl` (`recogniser` is `sarvam:saaras:v4`) and listen to a few files in
`$D/audio/finished/` (nothing cut off).

```bash
# 2b
uv run --no-sync natspeak bench run -o $D $COMMON --n 6 \
  --condition level0 --condition level1 --condition level2
```

Then judge, score and report as in "Judge, score, report" with `RUN=$D`. The four 2a utterances also have
`adaptive` and `redraw` rows; ignore those two conditions when picking. **Pick** the level (1 or 2) with the
most spans matched on `phone` across the two judges; on a tie, the lower level (cheaper). Write it down here
before step 3, together with which judge is primary. Call the level `L`.

## Step 3: test set on Sarvam bulbul:v3

`data/bench` is frozen: change nothing in response to it. Run in three slices into one folder, so a stop leaves
the four languages balanced.

```bash
export KIT_CACHE_MODE=record KIT_MAX_SPEND_INR=545 KIT_MAX_CHARS_SARVAM=125500
T=out/bench/test-sarvam
L=1                                        # from step 2
for N in 10 20 30; do
  uv run --no-sync natspeak bench run -o $T --vendor sarvam:bulbul:v3 --n $N --synth-channel phone \
    --channel phone --channel phone_noisy --channel wideband --loop-recogniser sarvam \
    --max-attempts 3 --max-cost 3 --redraw-level $L \
    --condition level0 --condition level$L --condition redraw --condition adaptive || break
done
```

Ceilings per slice, cumulative: `--n 10` INR 139.48, `--n 20` 270.79, `--n 30` 396.39, the same with `L` = 1
or 2.

## Step 4: ElevenLabs subset (run last, drop first)

`eleven_v3` is the model the pilot used.

```bash
export KIT_CACHE_MODE=record KIT_MAX_SPEND_INR=785 KIT_MAX_CHARS_ELEVENLABS=34000
E=out/bench/test-eleven
for N in 4 8 10; do
  uv run --no-sync natspeak bench run -o $E --vendor elevenlabs:eleven_v3 --n $N --synth-channel phone \
    --channel phone --channel phone_noisy --channel wideband --loop-recogniser sarvam \
    --max-attempts 3 --max-cost 6 --redraw-level 1 \
    --condition level0 --condition redraw --condition adaptive || break
done
```

Ceilings, cumulative: `--n 4` 14,742 characters and INR 128.50; `--n 8` 27,230 and 237.32; `--n 10` 33,760 and
294.77. If the cap stops the `--n 10` slice, the report is still good for what ran. `--max-cost 6` matters: at
ElevenLabs prices the default INR 2 an utterance stops the loop after about two attempts.

`--redraw-level` is the open-loop plan that `redraw` draws again. If step 2's level is not 1, change it here too;
with it as `level1` not among the conditions, `redraw` pays for its own first draw (already in the ceiling).

## Judge, score, report

Scoring is free (Kaggle GPU). The judge writes one line per clip **per engine**, so score each engine
separately, on its own copy of the run. Copy **before** scoring. `indic` has no English.

```bash
RUN=out/bench/test-sarvam                  # or dev-sarvam, test-eleven
uv run natspeak bench export $RUN              # writes $RUN/judge/audio/*.wav and manifest.jsonl
python3 scripts/kaggle_run.py judge --audio-dir $RUN/judge --manifest $RUN/judge/manifest.jsonl \
  --out $PWD/$RUN/transcripts.jsonl --timeout 14400
mkdir -p $RUN-indic && cp $RUN/*.json $RUN/*.jsonl $RUN-indic/   # no audio: scoring needs none
uv run natspeak bench score $RUN       --transcripts $RUN/transcripts.jsonl --model whisper
uv run natspeak bench score $RUN-indic --transcripts $RUN/transcripts.jsonl --model indic
uv run natspeak bench report $RUN
uv run natspeak bench report $RUN-indic -l hi-IN -l mr-IN -l gu-IN
```

- Timeout: whisper takes about 24 GPU-seconds per audio minute. Step 3 is up to about 1,500 clips, so allow
  2 to 3 GPU-hours (an estimate) of the 30 a week. 3600 s is enough for steps 2 and 4.
- `stats.json` in `out/kaggle/<slug>/` must show both engines; `indic_error` there means only whisper ran.
- English has one judge. Say so in the results.
- The report gives comparisons A and B on `phone` (primary) and `phone_noisy` (secondary). It must also say that
  the choice of `phone` was made after the pilot had seen 40 test utterances (the report does this itself).
- Hand-check `report/hand_check.csv` against the audio before quoting a miss rate.

## Resuming after a stop

Run the **same command** again (same folder and options). Finished conditions are skipped, and every answer
already paid for comes from `cache/`, so only what is missing is billed.

| Stop | What to do |
| --- | --- |
| `over budget` | Raise the cap only if the money is there; else report what ran |
| `402` | Out of vendor credit. Nothing was recorded for that condition |
| `429` | Wait a few minutes, rerun |
| `401`, `403` | `uv run python scripts/check_keys.py` |
| Rows with a 5xx or network error | Add `--retry-errors`. It redoes the conditions that gave no audio; a lost request may be billed twice |
| `the loop's recogniser failed` | Read the detail. A clip over 30 s cannot be sent to Sarvam: rerun with `--keep-failures` and report it. The flag covers the whole run, so read the log |
| Killed or out of memory | Rerun; a half-written last line is dropped |
| A different option value refused (`was run with budget=...`) | Use the original options, or a new folder |
| Judge failed or timed out | Rerun the judge command; nothing is billed by a vendor |

Never set `KIT_CACHE_MODE=live` (it pays again for cached requests) and never pass `--yes` (it waives the caps).

## Running the generated set

Written 29 December 2026, before the run. The run was made that day. The results are in
`out/bench/evalset-v4flash/RESULT.md` and `out/bench/evalset-eleven-v4/RESULT.md`. The text below is the plan of the run.
Before it, the run, export, score and panel commands were tried on the pilot's 16 lines with the synthetic voice,
invented voice names and made-up transcripts. The plan, the winning rule and the ceilings are in
[eval-plan.md](eval-plan.md).

`data/evalset/` has 672 lines. Two versions: `level0` is the line as written, `level1` with `--style v3` is natural
speech. New options: `--data`, `--style`, `--line`, `--line-voice`, `--line-speed`, and the channels `phone_bad` and
`phone_quiet`. Without them a run is what it was: `data/bench`, style v1.

### Ceilings

| | Characters | INR before tax | Cap (plan) |
| --- | --- | --- | --- |
| Pilot, 16 lines | 2,218 | 4.44 | INR 5 |
| Main, `--n 42`, `84`, `126`, `168` (cumulative; 168 includes the pilot's lines) | 37,809, 75,272, 113,134, 150,443 | 75.62, 150.54, 226.27, 300.89 | INR 320 in all |
| ElevenLabs `eleven_v4`, `--n 42` | 37,809 | 287.35 at list price, from the prepaid plan | 16,000 characters on their meter |
| Paid judges, phone line only | | US$0.73 | US$1.00 |
| Kaggle | | free, about 8.7 GPU-hours | 12 GPU-hours |

This prints the speech figures and calls nobody (add `--n` or `--line`):

```bash
uv run --no-sync natspeak bench ceiling --vendor sarvam:bulbul:v4-flash --data data/evalset --style v3 \
  --synth-channel phone --condition level0 --condition level1
```

### Before the pilot

1. **Money.** Check that each account can cover the caps below. Do not raise them to get past a stop.
2. **Voices.** Fill in `VOICES` below with four voices a language (ours are in [eval-plan.md](eval-plan.md)). A wrong name should come back as a 400
   (documented, not seen). Without voices, use `VOICES=()`: every line then gets Sarvam's default voice.
3. **Freeze.** Change nothing in `data/evalset/` or `src/natspeak/text/` from the pilot to the last score. A wording
   changed half way mixes two styles in one folder, and nothing here detects it.
4. **Caps.** They count the whole ledger. Read its total (command under "Money") and set each cap to that total plus the
   amount given below, once. Do not work them out again after a stop: that would raise the cap.

### Pilot

One line for each voice in each language, and each language once at speed 0.7 and once at 1.3.

```bash
export KIT_CACHE_MODE=record
export KIT_MAX_SPEND_INR=...       # the ledger's INR total, plus 5
export KIT_MAX_CHARS_SARVAM=...    # the ledger's Sarvam characters, plus 2,500
R=out/bench/evalset-v4flash
VOICES=(--line-voice hi-IN=A,B,C,D --line-voice mr-IN=A,B,C,D --line-voice gu-IN=A,B,C,D --line-voice en-IN=A,B,C,D)
SET=(--vendor sarvam:bulbul:v4-flash --data data/evalset --style v3 --text-only --line-speed "${VOICES[@]}"
  --condition level0 --condition level1 --synth-channel phone --channel phone --channel wideband
  --channel phone_noisy --channel phone_bad --channel phone_quiet)
PILOT=(); for id in hi-0161 hi-0118 hi-0143 hi-0004 mr-0005 mr-0158 mr-0035 mr-0148 \
  gu-0013 gu-0098 gu-0139 gu-0104 en-0153 en-0010 en-0071 en-0144; do PILOT+=(--line ev-$id); done
uv run --no-sync natspeak bench run -o $R "${SET[@]}" "${PILOT[@]}"
```

Then look before going on: `traces.jsonl` has 32 lines, each `error` is null, and `line` has the right voice and speed.
Listen to a few files in `$R/audio/finished/`: nothing cut off, 0.7 slower, 1.3 faster. If a voice is replaced, use a new
folder: this one refuses other voices.

### Main run

The same folder and options, so the pilot is not paid for twice. A stop leaves the languages balanced. New
disk is about 1.6 GB (the plan's estimate): check free memory and disk first.

```bash
export KIT_MAX_SPEND_INR=...       # the ledger's INR total before the pilot, plus 320
export KIT_MAX_CHARS_SARVAM=...    # the Sarvam characters before the pilot, plus 160,000
for N in 42 84 126 168; do
  uv run --no-sync natspeak bench run -o $R "${SET[@]}" --n $N || break
done
```

ElevenLabs is a separate result, run after Sarvam. Read their meter first. It has no `--line-speed`, because it ignores
the setting, and uses the kit's default voice. Our ledger counts 2.5 times their meter, so 16,000 there is 40,000 here.

```bash
export KIT_MAX_CHARS_ELEVENLABS=...       # the ledger's ElevenLabs characters, plus 40,000
export KIT_MAX_SPEND_INR=...              # the ledger after Sarvam, plus 305
uv run --no-sync natspeak bench run -o out/bench/evalset-eleven-v4 --vendor elevenlabs:eleven_v4 --data data/evalset \
  --style v3 --text-only --condition level0 --condition level1 --synth-channel phone --channel phone --n 42
```

### What stops a run

- A cap, a 401, 402, 403 or 429, a missing key, a cache miss in replay mode, or a full disk. Nothing is recorded for that
  condition. The table in "Resuming after a stop" says what to do. The same command carries on.
- Another style, data folder, set of voices or speed setting in the same folder: refused before anything is sent.
- A line without its tag, a voice slot with no name, or a speed outside the vendor's range: refused before anything is sent.
- `--line-speed` with any condition but `level0` and `level1`. All other pace settings stay refused by `--text-only`.
- A 400 does **not** stop it. It is recorded as an error and counts as not heard. Look for errors after the pilot.

### Judging

The full panel hears the phone line only. `bench panel` counts a missing answer as a vote against, so **never give it the
five-line folder**: cut out the phone line first. Commands for each judge are in [judges.md](judges.md), section 7.

```bash
uv run --no-sync natspeak bench export $R
mkdir $R-phone && cp $R/run.json $R/traces.jsonl $R-phone/
for f in rows clips; do grep '"channel": "phone",' $R/$f.jsonl > $R-phone/$f.jsonl; done
for c in phone wideband phone_noisy phone_bad phone_quiet; do      # one Kaggle job a line condition
  grep "|$c\"" $R/judge/manifest.jsonl > $R/judge/$c.jsonl; done
grep '"en-IN"' $R/judge/phone.jsonl > $R/judge/phone-en.jsonl      # for the fourth recogniser, English only
```

Give the paid judges `phone.jsonl` and `phone-en.jsonl` only. Their `--max-usd` limits their ledger's total, not the
run's, so set it to that total plus the plan's US$1.00. Score with `--strict-match`, each judge on its own copy
of `$R-phone`, then `bench panel $R-phone`. For the other four conditions, score whisper and indic on copies of `$R`.

**The report does not print the plan's main result.** It compares `level1` with `level0` under "exploratory", on all eight
kinds. The plan counts the six kinds with digits. That table has to be written before the result is read.
