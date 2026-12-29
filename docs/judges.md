# The recognisers that score the benchmark, and how far to trust them

The benchmark plays a clip to speech recognisers and asks whether the spoken value is in what they write. A "not heard"
can come from the voice, the phone line, the recogniser, or the program that reads the transcript (the matcher).
Everything here was measured on 24 December 2026, on small samples.

**In short**

- **The rule: a value is heard when at least two of three recognisers find it, in every language.** Hindi, Marathi and
  Gujarati use Whisper, IndicConformer and Gemini. Indian English uses Whisper, Gemini and Voxtral.
- **The score has a ceiling.** On clean clips where the value was spoken correctly, as far as a fourth recogniser can
  tell, two of three still missed 10 of 135. So a perfect voice would score about 93 in 100, not 100.
- **Compare conditions, not absolute scores**: before against after, on the same lines, by the same rule.
- **A value "heard" is not a value said well.** In its default mode the matcher accepts a date with no month name and a
  time with no AM or PM, so in the pilot two of the worst faults in `docs/friction.md` can score as heard. The benchmark uses
  strict mode, which rejects both. It still counts most faults of form as heard, such as paise said as a decimal.
- **No measure here uses a person** (section 4). Everything is machines agreeing with machines.

## 1. The recognisers

| | Whisper | IndicConformer | Gemini | Voxtral |
| --- | --- | --- | --- | --- |
| Model | `openai/whisper-large-v3` | AI4Bharat IndicConformer 120M, one per language, third-party ONNX export | `google/gemini-3.5-flash-lite` | `mistralai/voxtral-small-24b-2507` |
| Kind | speech recogniser, writes fluent text | speech recogniser, writes the sounds it hears (CTC) | general language model that takes audio | speech and language model |
| Votes in | hi, mr, gu, en | hi, mr, gu | hi, mr, gu, en | en |
| Runs on | Kaggle T4 | Kaggle T4 | OpenRouter (Google AI Studio) | OpenRouter (Mistral) |
| Cost per audio minute | free, about 24 GPU s | free, about 0.5 GPU s | US$0.0014 (586 calls) | US$0.0058 (103 calls) |
| Same answer twice? | not checked | not checked | 60 of 61 transcripts identical | not checked |

One more, Sarvam's Saaras v4 in `verbatim` mode, never votes. It is the read-back inside the adaptive loop, and the
reference for the false misses below.

## 2. Error rates

### Word error rate, same 10 FLEURS clips for all three

Recordings of real people reading, with known text. Lower is better.

| | hi-IN (4 clips, 102 words) | mr-IN (3, 58) | gu-IN (3, 64) |
| --- | --- | --- | --- |
| Whisper | 35.3% | 89.7% | 75.0% |
| IndicConformer | 18.6% | 17.2% | 23.4% |
| Gemini | 13.7% | 15.5% | 23.4% |

The largest sample for each:

| | hi-IN | mr-IN | gu-IN |
| --- | --- | --- | --- |
| Whisper, 34 clips (`docs/kaggle.md`) | 27.8% | 82.4% | 55.9% |
| IndicConformer, the same 34 | 21.5% | 24.7% | 22.7% |
| Gemini, 13 clips: the 10 above and 3 more from `data/eval/fleurs/` | 13.7% | 21.1% | 23.6% |

Digits against number words, spelling variants and split compounds count as errors, so part of each figure is not
mishearing. FLEURS is public; any of the three may have been trained on it. No error rate was measured for English, and
none for Voxtral.

### False misses on real vendor audio

Values that Saaras has right, missed on the same clean clip. Pilot lines: Sarvam `bulbul:v3` as typed, ElevenLabs
`eleven_v3` as typed and rewritten. One voice each, one take.

| | Whisper | IndicConformer | Gemini | Voxtral | **two of three** |
| --- | --- | --- | --- | --- | --- |
| Hindi | 7/34 (21%) | 5/34 (15%) | 0/31 (0%) | - | **2/34 (6%)** |
| Marathi | 6/31 (19%) | 10/31 (32%) | 4/31 (13%) | - | **3/31 (10%)** |
| Gujarati | 5/29 (17%) | 5/29 (17%) | 7/29 (24%) | - | **4/29 (14%)** |
| Indian English | 2/41 (5%) | - | 1/41 (2%) | 3/41 (7%) | **1/41 (2%)** |
| All | 20/135 (15%) | 20/94 (21%) | 12/132 (9%) | 3/41 (7%) | **10/135 (7%)** |

Gemini has 3 fewer values because it answered some Hindi clips in Latin letters. The reference is another recogniser, not
a listener, and it is Sarvam's own, so it may flatter Sarvam's voice. Before Voxtral, English needed both Whisper and
Gemini: 2/41 missed, 11/135 in all. The pilot's tables still use that older rule.

### False hits

In 26 values the matcher did not find the value in Saaras' transcript. The panel (older English rule) counted 6 of them
as heard, Whisper 11, Gemini 8, IndicConformer 1 of 23. Read by eye, 4 of the panel's 6 were spoken understandably and the
matcher could not read Saaras' wording ("four o five p m", "seven a m", a code with its letters in Devanagari). The other
two are a garbled Hindi amount and a Marathi date said as "three by eight".

## 3. Agreement on real vendor audio

540 pilot clips, 1,080 values: clean, phone line, and phone line with babble at 10 dB; as typed, slowed and rewritten.
kappa is agreement beyond chance (0 to 1).

| Pair | Clean | Phone | 10 dB | All | kappa, all |
| --- | --- | --- | --- | --- | --- |
| Whisper, IndicConformer | 180/261 (69%) | 161/261 (62%) | 181/261 (69%) | 522/783 (67%) | 0.33 |
| Whisper, Gemini | 276/353 (78%) | 253/339 (75%) | 230/346 (66%) | 759/1038 (73%) | 0.40 |
| IndicConformer, Gemini | 187/254 (74%) | 176/240 (73%) | 164/247 (66%) | 527/741 (71%) | 0.41 |

Pairs agree on about 7 values in 10. No recogniser can stand in for another, which is why three vote.

**Why English got a third.** With two recognisers both had to agree, and in babble that fell below either alone. Every
column uses the same 103 of the 135 English clips: all 45 at 10 dB, and 58 of the 90 clean and phone ones, where the spend
cap stopped the run.

| Values found | Whisper | Gemini | Voxtral | **two of three** | both Whisper and Gemini |
| --- | --- | --- | --- | --- | --- |
| clean | 63/66 | 63/66 | 62/66 | **64/66 (97%)** | 62/66 (94%) |
| phone | 56/59 | 56/59 | 57/59 | **57/59 (97%)** | 55/59 (93%) |
| 10 dB | 66/99 | 66/99 | 66/99 | **69/99 (70%)** | 53/99 (54%) |

Voxtral was picked from OpenRouter's list for being a speech model; no other candidate was tried.

**Louder babble says little.** At 5 dB Whisper found 1 of 79 Sarvam values and 11 of 41 ElevenLabs values as typed. In an
earlier trial at 5 dB Gemini found 2 of 31.

## 4. What is not known: the panel against people

No count on this page comes from a person listening. A listening pilot by one person helped find where to look, and it is
not counted. So we do not know how often a value that the panel misses would be missed by a caller. What the recognisers
themselves show:

- Two of three missed 10 of 135 values that a fourth recogniser had right on the same clean clip (section 2). A panel miss
  is not proof of a speech fault.
- The panel also counted 6 of 26 values as heard where the matcher did not find the value in Saaras' transcript (section 2).
- Pairs of recognisers agree on about 7 values in 10 (section 3).

## 5. How each writes numbers, and how it fails

Transcripts with a digit in them, clean and phone clips of the pilot:

| | hi | mr | gu | en |
| --- | --- | --- | --- | --- |
| Whisper | 79 of 90 | 82 of 90 | 87 of 90 | 90 of 90 |
| IndicConformer | 0 of 90 | 9 of 90 | 0 of 90 | - |
| Gemini, asked for words | 19 of 86 | 28 of 86 | 28 of 84 | 50 of 90 |
| Voxtral, asked for words | - | - | - | 49 of 58 |

The matcher reads digits (ASCII and native) and number words alike.

**Whisper** garbles Marathi and Gujarati words, and put Latin-letter words in 28 of 90 Gujarati transcripts. It drops or
adds repeated digits (9112233004 as 912233004). On noise it loops or invents text; the kernel redoes a looping clip and
marks it `retried_for_repetition`.

**IndicConformer** writes words, some in spellings the matcher rejected at the time: "सताईस" for सत्ताईस, "फ़बरवई" for फ़रवरी, and "ती३" for
तीन, a digit glued to letters. Where it writes digits they are often wrong (19,500 as १९०५०). It is weakest on codes, 44 of
108 on clean and phone audio, partly because it spells letters in Indic script. For codes the vote in effect needs Whisper
and Gemini both.

**Gemini**
- **writes wrong numbers that look right.** 7,850 came out as ७८४५. Nothing in the text shows doubt.
- **repairs bad speech.** ElevenLabs garbled "पचास पैसे" in `hi-b03`. Saaras, Whisper and IndicConformer wrote "पचास सौन",
  "पच्चा सौन" and "पच्चास संड". Gemini wrote "पचास पैसे", so for Gemini alone the value counted as heard. The other two
  outvoted it. This is the case against using Gemini alone.
- **answers in Latin letters** now and then: 21 of 405 Hindi, Marathi and Gujarati clips. In the pilot those have no Gemini
  vote, so the other two must agree.
- **is weakest on Gujarati codes.** `GB-70T-5115` became `7051156`: the T was lost and "છે" (is) was heard as "છ" (six).

**Voxtral** had two clean misses that both others got right, both dates: "6th of 2027" (February dropped) and "910 2027".

**The matcher** (`natspeak.text.entities`), tried by hand at 12:00 on 24 December, before it was corrected at 12:47:
- too kind: "six two twenty twenty seven" passes as 6 February, "नौ एक दो हज़ार सत्ताईस" as 9 January, "छः बजकर तीस मिनट" as
  18:30, and "12450 or 12460" as 12,450;
- too strict: it misses "four o five p.m.", Gujarati dates read "nine by ten" (નવ બાય દસ), the misspellings above, and codes
  whose letters are written in Indic script.
- tried again on the corrected version: strict mode rejects the first three and still passes "12450 or 12460". Both modes now
  read "four o five p.m.", सताईस, ती३ and `KB47D9` with its letters in Devanagari. They still miss "nine by ten" and फ़बरवई.

**Spelling repair.** The pilot tables apply a spelling repair (a script that is not in this repository) to every recogniser. It was written from Whisper's
misses: it adds 97 values to Whisper, 2 to IndicConformer and 0 to Gemini. The benchmark uses none.

## 6. The scoring rule in detail

- Heard: at least two of the three recognisers for that language match the value.
- No usable answer from a recogniser is a vote against. Two matches are always needed.
- Report each recogniser alone beside the vote, and the number of missing answers.
- None of the three may be the recogniser the adaptive loop used. `bench score` refuses that.
- The rule was fixed before any test clip of the benchmark was scored. Voxtral was chosen on the
  pilot's English clips, which are test lines.

## 7. Commands

Score each recogniser in its **own copy** of the run folder, then let them vote. `bench score` leaves a row alone when the
file has no transcript for it, so in a shared folder a failed clip would keep the previous recogniser's score.

```bash
# Clips and manifest from a benchmark run
uv run natspeak bench export RUN                       # writes RUN/judge/manifest.jsonl

# Whisper and IndicConformer: free, 3 to 6 minutes for a few dozen clips
python3 scripts/kaggle_run.py judge --audio-dir RUN/judge --manifest RUN/judge/manifest.jsonl \
  --out RUN/transcripts.jsonl                      # --engines whisper or --engines indic for one

# Gemini: paid
uv run python scripts/judge_openrouter.py --audio-dir RUN/judge --manifest RUN/judge/manifest.jsonl \
  --out RUN/gemini.jsonl --max-usd 0.60            # caps all runs so far plus this one, see below
uv run python scripts/judge_openrouter.py --ledger-total      # what all runs have spent; makes no call

# Voxtral: paid, English only. MANIFEST_EN holds the en-IN lines of the manifest
uv run python scripts/judge_openrouter.py --audio-dir RUN/judge --manifest MANIFEST_EN \
  --out RUN/voxtral.jsonl --model mistralai/voxtral-small-24b-2507 --concurrency 1 --max-usd CAP

# One copy of RUN per recogniser, then the vote and the report
uv run natspeak bench score RUN-whisper --transcripts RUN/transcripts.jsonl --model whisper --strict-match
uv run natspeak bench score RUN-indic   --transcripts RUN/transcripts.jsonl --model indic --strict-match
uv run natspeak bench score RUN-gemini  --transcripts RUN/gemini.jsonl  --scorer-name gemini --strict-match
uv run natspeak bench score RUN-voxtral --transcripts RUN/voxtral.jsonl --scorer-name voxtral --strict-match
uv run natspeak bench panel RUN --judge RUN-whisper --judge RUN-indic --judge RUN-gemini --judge RUN-voxtral
uv run natspeak bench report RUN
```

These lines are put together from each command's options; they were not run end to end for this page.

**The paid recognisers** (`scripts/judge_openrouter.py`, changed on 24 December; its docstring is the reference)

- **What is sent:** the audio, the language and the prompt. Never the reference text, the clip id or a file name.
  Temperature 0, seed 0, lowest reasoning effort.
- **`--max-usd` caps the ledger's total for the cache folder, not one run.** To allow US$0.30 more, pass the
  `--ledger-total` figure plus 0.30. The ledger is `cache/openrouter_judge.ledger.jsonl` (made by the script, not in the repository). It started empty: calls made
  before it existed are not in it.
- **Voxtral needs a cap well above its bill.** Each call's worst case is reserved first, at 35 audio tokens a second, which
  is about US$0.03 for a clip that costs US$0.0008.
- **Cache:** answers are in `cache/openrouter_judge/`, keyed by audio, model, prompt and settings. A rerun costs nothing.
  Network and HTTP failures are not cached. `--retry-failed` asks and pays again for a cached answer that was no transcript.
- **Timeouts:** a request that got no answer is sent once more, and each is counted at its worst-case cost.
- **Failed clips** are not in `--out`. They are in `<out>.failed.jsonl` with a status. Read it before quoting a percentage.
- **Wrong script:** a Hindi, Marathi or Gujarati clip answered in the wrong script is asked for once more. If that does not
  help, its line in `--out` has `"wrong_script": true` and is scored like any other.
- **Exit codes:** 3, stopped at the cap: raise `--max-usd`. 4, stopped by a 401, 402, 403, five rounds of 429, or a ledger
  that cannot be written: fix the cause and run the same command.

## 8. Why this Gemini model

From OpenRouter's model list, 24 December 2026, Gemini models with audio input (US$ per million tokens, audio in / text
out):

| Model | Price | |
| --- | --- | --- |
| `google/gemini-3.5-flash-lite` | 0.30 / 2.50 | **chosen**: no end date listed |
| `google/gemini-3.1-flash-lite` | 0.50 / 1.50 | older |
| `google/gemini-2.5-flash-lite` | 0.30 / 0.40 | two generations old, not tried |
| `google/gemini-3.8-flash` | 0.825 / 4.125 | tried, rejected |
| `google/gemini-4-hydrogen`, `gemini-helium` | 1.50 / 7.50 | not tried |

`gemini-3.8-flash` heard some values that the lite model missed, at two to three times the cost. But Google's safety
filter blocked harmless clips, or cut the transcript off part way: at least 4 of 60, one of them a FLEURS sentence about
ocelots. A judge that drops the end of a sentence loses the values there.

**Sources.** `docs/kaggle.md` for the FLEURS figures. The pilot's clips, scores and transcripts are not in this repository.
Paid calls in the two cache folders by 12:05 on 24 December: US$0.12 on Gemini, US$0.08 on Voxtral. The
10-clip and 13-clip error rates, the 60 of 61 repeat, the 5 dB Gemini trial and the `gemini-3.8-flash` trial come from
the first version of this page; their raw output was not re-scored here.
