# Sarvam text-to-speech (Bulbul)

**Status: verified on 2026-12-24** by the live probe (`data/probe/findings.md`) on `bulbul:v3` and `bulbul:v4-flash`,
default voices, in hi-IN, mr-IN, gu-IN and en-IN: `pace` (0.7 and 1.3 obeyed; mild steps less reliably), `pitch` (±0.4),
`loudness` (0.6 and 1.8), `temperature` (0.01), 24 kHz WAV, no timestamps, `enable_preprocessing` (accepted, no effect on
what we measured). Other formats and `dict_id` still rest on the documentation. Readings below are one take each,
transcribed by a recogniser (Saaras v4), not yet heard by a person. Two errors were seen live: no credit is 402, `{"error": {"message": "No credits available.", "code":
"insufficient_quota_error", "request_id"}}`, and a wrong key is 403 with code `invalid_api_key_error`.

## What the probe found

| Topic | Seen on 2026-12-24 |
| --- | --- |
| `pace` | Obeyed at 0.7 and 1.3 on both models and all four languages (achieved 0.75 and 1.34 on v4-flash, 0.69 and 1.33 on v3; medians of 16 clips). Mild steps are less reliable: 0.85 gave 0.94 on v3 in Hindi, 1.15 gave 1.04 on v4-flash in English (4 clips each) |
| `pitch`, `loudness` | Both work on both models. `pitch` ±0.4 moved F0 by about -3 to +4 semitones, unevenly |
| Punctuation | No length control. v4-flash: a line break gave 520 to 597 ms (12 clips), comma or stop about 250 ms. v3: in Hindi a comma or line break usually drew none; the danda always did |
| Repeats | The same request never returned the same audio, also at `temperature` 0.01; duration varied by a median 15% on v4-flash and 19% on v3 (6 sentences, 3 takes) |
| Readings, v4-flash | 48 of 71 one-value sentences correct, 16 odd, 7 wrong; 19 of 20 correct in Indian English. In hi, mr and gu AM/PM is dropped (6 of 6) and code digits are in English (6 of 6); `₹` is "rupees" in mr and gu (4 of 4); paise are read as decimals (4 of 4) |
| Readings, v3 | 32 of 48 correct, 10 odd, 6 wrong, with the same faults: AM/PM 6 of 6, codes 6 of 6, "rupees" 4 of 4. In longer lines, paise as decimals 7 of 7 and clock word doubled 10 of 11 |
| Latency | Median 572 ms (v3), 383 ms (v4-flash) for one short sentence |
| `enable_preprocessing: true` | Accepted (200). The same readings as with it off: AM/PM, paise, doubled clock word, English code digits and "rupees" unchanged; no visible change in duration or latency. 48 v3 and 16 v4-flash readings plus 19 v3 lines, one take each (`data/probe/preprocessing.csv`) |

The guide recommends it: "Set `enable_preprocessing=True` and write numbers, dates and currency the way they appear in
print." Its "Punctuation controls pauses" table lists a comma as "Short pause" and a line break as "Pause between
paragraphs". Source: https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/best-practices.md, read
2026-12-24.

| Page | Fetched |
| --- | --- |
| https://docs.sarvam.ai/api/migrations/from-elevenlabs/text-to-speech.md | 2026-12-18 |
| https://docs.sarvam.ai/api-reference/text-to-speech/convert.md | 2026-12-18 |
| https://docs.sarvam.ai/api/api-guides-tutorials/models/bulbul.md | 2026-12-18 |
| https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/ (overview, best-practices, bulbul-v3-best-practices, rest-api) | 2026-12-18 |
| https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/how-to/ (adjust-the-tone, adjust-the-loudness, adjust-the-speed) | 2026-12-18 |
| https://docs.sarvam.ai/api/developer-tools/build-with-ai.md | 2026-12-18 |
| https://docs.sarvam.ai/changelog/ (entries from October to December 2026) | 2026-12-18 |
| https://docs.sarvam.ai/changelog/2026/12/23.md, and the convert and adjust-the-speed pages again | 2026-12-24 |
| https://docs.sarvam.ai/asyncapi.json (WebSocket messages) | 2026-12-24 |
| https://docs.sarvam.ai/api/getting-started/ (pricing, rate-limits) | 2026-12-24 |

## What changed since 2026-12-18

- **`pace` is now relative to the voice** (23 December). Final speed = the voice's built-in speed × `pace`, limited to
  0.5 to 2.0. Existing voices sound the same. Nine new v4-flash voices are faster than 1.0: 1.2 for
  `spoorthi_kn_customer`; 1.15 for `manas_or_customer`, `sahana_kn_customer`, `subhashree_or_customer`; 1.1 for
  `chiranjeevi_te_stories`, `manjunath_kn_ivr`, `rashmita_or_companion`, `sreejith_ml_customer`,
  `thenmozhi_ta_customer`. None of them is Hindi, Marathi, Gujarati or English.
- 39 new v4-flash voices, in Odia, Telugu, Kannada, Tamil and Malayalam.
- Prices are the same: INR 3 per 1,000 characters on v3 and INR 2 on v4-flash. 150 requests a minute.
- **No timestamps over the WebSocket either.** Its `event` messages carry the clock time of the event, not word times.

## Request

`POST https://api.sarvam.ai/text-to-speech`, JSON body, header `api-subscription-key`.

| Field | Values | Default |
| --- | --- | --- |
| `text` (required) | 1 to 2,500 characters | |
| `language_code` (required) | `hi-IN`, `mr-IN`, `gu-IN`, `en-IN` and 7 more, on both models | |
| `model` | `bulbul:v3`, `bulbul:v4-flash` | `bulbul:v3` |
| `speaker` | 37 names on v3; 200+ personas such as `simran_en_customer` on v4-flash. Not shared between models | `shubh` (v3), `shubh_enhi_ads` (v4-flash) |
| `pace` | 0.5 to 2.0, times the voice's own speed | 1.0 |
| `pitch` | -0.5 to 0.5 (the docs give no unit) | 0.0 |
| `loudness` | 0.1 to 2.5 | 1.0 |
| `temperature` | 0.01 to 1.0 | 0.6 |
| `speech_sample_rate` | 8000, 16000, 22050, 24000, 32000, 44100, 48000 | 22050 |
| `output_audio_codec` | `wav`, `linear16`, `mp3`, `flac`, `opus`, `aac`, `mulaw`, `alaw` | `wav` |
| `enable_preprocessing`, `dict_id`, `enable_cached_responses` | see the reference | |

A wrong speaker for the model, or a value out of range, is documented as a 400.

## Response

200: `{"request_id": str | null, "audios": [base64, ...]}`. There are no timestamps.

Errors (400, 402, 403, 422, 429, 500): `{"error": {"request_id", "message", "code"}}`. A missing or wrong key is
403 on this endpoint.

## Conflicts

| Topic | One side | Other side |
| --- | --- | --- |
| `pitch` and `loudness` on v3 and v4-flash | Our first assumption was that Sarvam's pages contradict each other | The reference, the model page, the how-to pages and both best-practices pages now say both work on both models. We found no page that disagrees, and the probe saw both move the right way on both models (4 sentences each) |
| `bulbul:v2` | Our first assumption was that it returns 400 "deprecated" | The reference no longer lists it as a model. No page we read gives its error |
| Language field | The Python SDK's WebSocket `configure()` names it `target_language_code` | The REST body uses `language_code`, and the docs say the SDK sends that name |
| `audios` with more than one item | The reference text says each item is base64 audio to decode; most samples read only `audios[0]` | The reference's JavaScript sample and the ElevenLabs migration page join all items into one string, then decode once |
| SSML | Our first assumption was that Sarvam has none | Agrees: best-practices says v4-flash does not support SSML |

## Adapter choices

- `params` go into the body unchanged, with no range checks, so the probe sees Sarvam's own answer.
- Sarvam's `pitch` is not in semitones. `pitch: 2` is out of range here, unlike the synthetic provider.
- We ask for 24,000 Hz WAV unless `params` say otherwise.
- With voice `default` we send no `speaker`, so each model uses its own default.
- If every item in `audios` starts like a whole file, we decode each one and join the sound; their sample rates must
  match. Otherwise the items are treated as pieces of one file and joined before decoding.
- We refuse `mulaw`, `alaw`, `aac` and `opus` before sending, because we cannot be sure of decoding them.
- The docs do not say whether `linear16` has a WAV header. The adapter accepts both.
