# Plan for the evaluation

Written 28 December 2026, revised 29 December, before the run. The run has since been made. The results are in
`out/bench/evalset-v4flash/RESULT.md` and `out/bench/evalset-eleven-v4/RESULT.md`.

## In short

- 672 new lines with 1,600 values, each spoken in two versions by Sarvam. ElevenLabs speaks a quarter of them.
- Three recognisers judge each clip. No person listens.
- The headline number is the **value error rate**: the share of values that did not get through.

## The pilot

Everything before this run is the pilot: the 294-value benchmark, and a listening pilot by one person that helped find
where to look. It is not counted here, not used to calibrate, and not a gate.

## What is fixed before the run

| Item | Choice |
| --- | --- |
| Compared | **As written** against **natural speech** (default settings), on the same lines. No read-back |
| Main voice | Sarvam `bulbul:v4-flash`, all 168 lines a language |
| Second voice | ElevenLabs `eleven_v4`, the first 42 lines a language, reported on its own |
| Lines | `data/evalset/`: 50 values a language of each of 8 kinds. Frozen from now until the last score |
| Headline | Value error rate on the phone line, over the six kinds with digits (1,200 values a version on Sarvam) |
| Winning rule | A version is better if the 95 % interval of the difference leaves out zero. Otherwise we say "within noise" |
| Line conditions | Clean, phone, bad phone (street noise at 5 dB, 3 % of packets lost). Made on this laptop, free |
| Narrators, speed | Four Sarvam voices, speed 0.7, 1.0 or 1.3. One voice and speed a line, the same in both versions. ElevenLabs: one voice |
| Ceilings | Sarvam INR 310 before tax; OpenRouter US$1.00; ElevenLabs 16,000 credits; Kaggle 9 of 30 free GPU-hours |

- Before the run the Kaggle ceiling was raised from 9 to 12 GPU-hours (used 3.74) and the Sarvam ceiling from INR 310 to
  INR 320 before tax (spent INR 296.00 at list price). The run stayed under both.
- Every rate is shown with its sample size and interval.
- The interval resamples whole sentences, not lines. One sentence makes up to four lines, and those tend to fail together.
- On Sarvam the run should detect a change of about 4 points in the headline, and on ElevenLabs about 8. Both are estimates.
- Names and addresses are reported apart, because natural speech hardly changes them.
- Natural speech repeats phone numbers and codes. If the two sayings differ, the first one decides.
- `eleven_v4` ignores speed, so its lines run at its own speed.

## The lines

A reviewer read the first version of the set, and it was rebuilt. Counts and every new sentence are in
`data/evalset/README.md`.

- 672 lines and 1,600 values, as before. Each language has 55 to 73 different sentences, none used more than four times.
- Codes now include 10 to 14 digit order and account numbers, and the last four digits of a card or account.
- Phones now include toll-free, landline and hyphenated numbers.
- Amounts suit their sentence, and about 18 a language are round, so ₹150, ₹1,500 and ₹2,500 are there.
- The first 42 lines of each language are a fair sample of its kinds, for ElevenLabs.

| Question | Does the set answer it? |
| --- | --- |
| Is natural speech better, all six digit kinds together? | Yes. This is the headline |
| Is it better for one kind, all languages together (200 values)? | Only a large effect, about 9 points |
| Is it better in one language, all six kinds (300 values)? | Only a large effect, about 8 points |
| Which language is best? | No. Sentences and judges differ between languages |
| One kind in one language, or one written format? | No. Too few values: read them for direction |
| Does a voice or a speed matter for one kind? | No |

**Sarvam's four voices**, the same in every language, our default choice:
`shubh_enhi_ads`, `aparna_hi_customer`, `ratan_hi_customer_expressive`, `simran_en_customer`, for voice slots 1 to 4.

- Sarvam's page says any of its voices speaks any of its languages. It recommends the second and third for Hindi.
- Only the first has been used here before, as the model's default. The pilot must show that the other three work.
- ElevenLabs keeps its one voice, `21m00Tcm4TlvDq8ikWAM`, because no other has been used in this repo.
- Pilot lines, one a voice in each language, with speeds 0.7 and 1.3: hi-0120 hi-0123 hi-0113 hi-0039, mr-0159 mr-0078
  mr-0035 mr-0021, gu-0028 gu-0139 gu-0004 gu-0090, en-0113 en-0095 en-0004 en-0115. The runbook's list is for the old set.

## The judges

The paid judges are two recognisers that write down what each clip says, called through OpenRouter: Google's Gemini
Flash-Lite, and Mistral's Voxtral for English only.

**A value is heard if two of these three write it**, by the strict matcher:

| Hindi, Marathi, Gujarati | Indian English |
| --- | --- |
| Whisper, IndicConformer, Gemini Flash-Lite | Whisper, Voxtral, Gemini Flash-Lite |

- Whisper large-v3 and IndicConformer are open models that we run on Kaggle's free GPU.
- None of the judges is made by Sarvam or ElevenLabs, so no vendor marks its own voice.
- No judge is told the expected value. A clip a judge fails on is sent once more, then counts as not heard by that judge.
- Whisper was weak in Marathi and Gujarati on an earlier 34-clip check, so those two lean on the other two judges.
- The three-judge rule covers the phone line. Clean and bad phone use only the free judges, each shown on its own:
  two for the Indian languages, Whisper alone for English.
- Sarvam's and ElevenLabs' recognisers are not used: each would be marking its own maker's voice, and ElevenLabs' needs
  new code.

Judging should take about 20 minutes on OpenRouter and 6.5 GPU-hours on Kaggle (estimates from the pilot's speed).

## What we measure

"Ready" means the code exists today. "Part" means some of it does.

### Failures: the value is wrong or lost

| Measure | How | Data | Code |
| --- | --- | --- | --- |
| **Value error rate** (headline) | Values not heard, divided by values sent; by kind, language, format, voice, speed | Panel verdicts | Ready; the splits by format, voice and speed are missing |
| Digit or character error rate, phones and codes | Characters added, dropped or changed, divided by characters sent; middle judge of three | Transcripts | Missing |
| Digit dropped, added, changed or swapped | The same alignment, sorted by type | Transcripts | Missing |
| Wrong magnitude | Off by 10, 100, 1,000, or lakh for crore | Transcripts | Missing |
| Wrong unit or currency | Another unit or currency after the right number | Transcripts | Part: currency |
| Day and month swapped, or month not named | The matcher's reason | Transcripts | Part: reasons are not counted |
| AM or PM lost or wrong | The matcher's reason | Transcripts | Part: the same |
| Code or phone read as one number | Hundreds or thousands inside the value | Transcripts | Part: pilot script |
| Digits in the wrong language | English digit words in an Indian-language line | Judges that write numbers as words | Part: pilot script |

A fault type counts when two judges show it. If only one judge can show it, the count is marked "one judge".

### Friction: the value is right but costs the listener

| Measure | How | Data | Code |
| --- | --- | --- | --- |
| Extra length | Seconds and words, natural speech against as written | Audio, sent text | Part: seconds |
| Speaking rate over the value | Digits or syllables a second | Word times, clean clip | Part |
| Pause before the value and between groups | Silence at those points, in milliseconds | Word times, clean clip | Part |
| Thin agreement | Share of heard values with two judges, not three | Panel votes | Missing, small |
| Loss on worse lines | Each free judge's error rate on phone and bad phone, less clean | Transcripts | Part |
| Two sayings disagree | First and second saying of a repeated value read differently | Transcripts | Part |
| Faults of form | "Point" in rupees, clock word said twice, English "rupees" | Transcripts | Part: pilot script |

ElevenLabs returns times with its speech. Sarvam returns none and these judges give none, so Sarvam's rate and pauses come
from our offline segmenter. They are estimates.

## Which ElevenLabs size

We took the first 42 lines a language (400 values, about 14,700 credits), not all 168 (1,600 values, about 59,200
credits). The smaller size answers whether natural speech does harm or clear good on a second voice. It can show a change
of about 8 points, and the larger about 4 (estimates).

## Before it can run

1. A pilot of 16 lines, to check that all four voices work in all four languages. Its clips count in the main run.
2. The script for the measures marked "Missing" or "Part". It works on saved files, so it can come after the speech.
3. The new winning rule in the report, resampled by sentence and over the six kinds. It still uses the old double test.

Both judge scripts exist, and `natspeak bench run` takes the data folder, wording, voices, speed and bad phone
(`docs/adapt-runbook.md`, last section). The run writes about 2 GB to disk (estimate).

## What it cannot show

- Whether a person can write the value down, or finds it natural. Recognisers only stand in for that.
- Whether a gain comes from the wording or from saying a number twice.
- Anything about real callers' mix of values. The lines are invented, and nobody fluent has read the new ones.
