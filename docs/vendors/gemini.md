# Google Gemini: speech-to-text and speech generation (AI Studio API)

**Status: verified on 2026-12-24** with a few calls. Transcription: one Hindi clip from `gemini-3.8-flash-lite-tts`, by
`gemini-transcribe-1` and by `gemini-3.5-flash-lite`. Speech: 13 `gemini-3.8-flash-tts` clips, voice `Kore`, in all four languages.
The wrong-key answer was seen live too. Pause tags, raw PCM, `text_normalization` and `custom_vocabulary` have not been
tried, nor transcription in Marathi, Gujarati or Indian English.

| Page | Fetched |
| --- | --- |
| https://ai.google.dev/gemini-api/docs/transcribe, /docs/models/gemini-transcribe-1 | 2026-12-24 |
| https://ai.google.dev/gemini-api/docs/audio, /docs/structured-output | 2026-12-24 |
| https://ai.google.dev/gemini-api/docs/speech-generation | 2026-12-24 |
| https://ai.google.dev/api/interactions-api, /gemini-api/docs/api-errors, /docs/troubleshooting | 2026-12-24 |
| https://ai.google.dev/gemini-api/docs/pricing, /docs/rate-limits | 2026-12-24 |

Everything goes to one address: `POST https://generativelanguage.googleapis.com/v1beta/interactions`, JSON body, header
`x-goog-api-key`. The older `generateContent` still works, but Google calls it legacy. Speech generation exists only in
`v1beta`. We send `"store": false`, so Google does not keep the interaction for later retrieval.

**Privacy:** on the free tier, Google uses what you send to improve its products. Send only invented text there.

**What the probe found** (`data/probe/findings.md`; one take each, transcribed by a recogniser, not yet heard by a person):

- **Speed.** `speech_metadata.style` "speak slowly" gave 0.58 to 0.59 of the default speaking speed and "speak fast" 1.63 (3
  clips, Hindi and Marathi).
- **Readings, 8 of 71 planned.** `₹12,450` was right in all four languages. `09/01/2027` was read as bare numbers with no month
  in all four ("nine one 2027"), so day and month can be swapped. Times, phone numbers and codes were not reached.
- **Limits.** The free tier answered 429 twice: "limit: 3 requests per minute" after 5 clips, and later "limit: 10 requests
  per day" after 8 more.

## Speech-to-text

| | `gemini-transcribe-1` (our default) | A general model, such as `gemini-3.5-flash-lite` |
| --- | --- | --- |
| What it is | A speech-to-text model, new in December 2026 | A language model that can listen |
| Input | `[{"type": "audio", "data": <base64>, "mime_type": "audio/wav"}]` | The same, after a text instruction |
| Options | `generation_config.transcription_config`: `language_codes` (`hi-IN`, `mr-IN`, `gu-IN`, `en-IN`), `mode`, `custom_vocabulary` | `response_format` with `mime_type: application/json` and a `schema` |
| Word times | Yes, in `verbatim` mode | No (it can be asked, but would be guessing) |
| Answer | `steps[].content[].text`, with `annotations` of type `word_info` | `{"transcript": …}` in the same place |

`word_info` holds `text`, `start_offset` and `end_offset` (such as `"0.120s"`), and `start_index`/`end_index`, which
count **UTF-8 bytes**, not characters. We do not use the indexes.

**Temperature 0 is not possible.** Gemini 3.5 Flash-Lite, 3.6 Flash, 3.8 Flash and all Gemini 4 models ignore
`temperature` without a warning, and Google says to remove it because later models may refuse it. We do not send it.

A general model may repair what it hears, and a plausible wrong amount is worse than an obvious gap. Our instruction
forbids guessing, but nothing enforces that. Prefer `gemini-transcribe-1` as a judge.

## Speech generation

```json
{"model": "gemini-3.8-flash-tts", "store": false,
 "input": [{"type": "user_input", "content": [{"type": "text", "text": "आपका कोड <short pause> 472 है।",
            "annotations": [{"type": "speech_metadata", "style": "clear and slow"}]}]}],
 "response_format": {"type": "audio", "mime_type": "audio/wav", "sample_rate": 24000},
 "generation_config": {"speech_config": [{"voice": "Kore", "language": "hi-IN"}]}}
```

| Topic | What the pages say |
| --- | --- |
| Models | `gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts`. Both list Hindi, Marathi, Gujarati and English |
| Indian English | Not listed separately. The voice library has regional accents (`GET /v1beta/voices?language_code=en-IN`) |
| Style | `speech_metadata.style`, free text, for a whole turn: emotion, pace, pitch, volume |
| Pauses | `<short pause>` and `<long pause>` in the text, with no stated length. No SSML |
| Emphasis | Capital letters. **Devanagari and Gujarati have none**, so there is no documented way to stress a word there |
| Numbers | `text_normalization`: `auto`, `enabled`, `disabled`, only in the object form of `speech_config` |
| Output | WAV (24 kHz, 16-bit, mono) or `audio/l16`, `audio/mulaw`, `audio/alaw`; 8, 16 or 24 kHz. No MP3 |
| Timings | None |

The answer has the audio in `steps[].content[]` with type `audio`, as base64.

## Errors

| | Documentation | What we saw |
| --- | --- | --- |
| Wrong key | 401, `{"error": {"code": "authentication", "message"}}` | **400**, and a JSON **array**: `[{"error": {"code": 400, "message": "API key not valid…", "status": "INVALID_ARGUMENT", "details": […]}}]` |

Our cache keeps a 400 for good as a refused request, so a mistyped key would have been stored as a finding about the
text. `post_interaction` therefore reports this answer as 401.

## Price and limits

| Model | USD per million tokens, in / out | Free tier |
| --- | --- | --- |
| `gemini-transcribe-1` | 1.25 audio / 7.50 text | 30 requests a minute, 300 a day |
| `gemini-3.5-flash-lite` | 0.30 / 2.50 | Yes; limits are shown only in AI Studio |
| `gemini-3.8-flash-tts` | 0.50 text / 9.00 audio, **doubling on 2027-01-01** | Yes; the pages show limits only in AI Studio. Seen in 429 answers: 3 requests a minute, 10 a day |
| `gemini-3.8-flash-lite-tts` | 0.50 text / 6.00 audio, **doubling on 2027-01-01** | Yes; limits are shown only in AI Studio |

Measured on one 3.76 s Hindi clip: 94 audio tokens to make it (25 a second), and 8 output tokens to transcribe it.
Word times are not counted as output tokens. The list-price cost was INR 0.017 on `gemini-transcribe-1` and 0.008 on
`gemini-3.5-flash-lite`.

## Friction for our use case

| Finding | Evidence |
| --- | --- |
| `verbatim` still writes digits | A spoken 472 came back as `472`, so how it was read out is lost |
| A code is one word with one time span | `472` from 1.64 to 3.48 s |
| A pause is counted into the word before it | "कोड" was given 0.56 to 1.64 s; our `<short pause>` came right after it. Do not measure pauses from these times |
| Pace and pauses have no numbers | Only words such as "slow" and two pause tags |
