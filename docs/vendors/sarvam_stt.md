# Sarvam speech-to-text (Saaras v4)

**Status: verified on 2026-12-24.** Request and answer were checked on one Hindi clip in `verbatim` and `transcribe` mode. The
probe has since made 539 calls, mostly in `verbatim` mode, in Hindi, Marathi, Gujarati and English. Its accuracy on them was
not measured: nobody has listened. A wrong key gave 403 with code `invalid_api_key_error`. Null times and
`keyterms` rest on the documentation.

| Page | Fetched |
| --- | --- |
| https://docs.sarvam.ai/api-reference/speech-to-text/transcribe.md | 2026-12-18 |
| https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/how-to/word-level-timestamps.md | 2026-12-18 |
| https://docs.sarvam.ai/changelog/2026/11/26.md | 2026-12-18 |
| The transcribe and word-level-timestamps pages again; pricing and rate-limits | 2026-12-24 |

## Request

`POST https://api.sarvam.ai/speech-to-text`, multipart form, header `api-subscription-key`. The REST endpoint is for
clips under 30 seconds; longer audio needs the Batch API.

| Field | Value we send | Notes |
| --- | --- | --- |
| `file` | the WAV | 16 kHz works best; channels are merged |
| `model` | `saaras:v4` | Word timestamps work on v4 only |
| `mode` | `verbatim` | Also `transcribe`, `codemix`, `translit`. `translate` has no word timestamps |
| `language_code` | `hi-IN`, `mr-IN`, `gu-IN` or `en-IN` | 22 Indian languages and English; `unknown` detects it |
| `timestamp_granularity` | `word` | Another model or mode returns 400 |
| `keyterms` | only if asked | Up to 50 terms of up to 64 characters, as a JSON array in one field; v4 only. Favours those words, so never use it when checking whether they were audible |

`verbatim` keeps numbers as they were spoken. `transcribe` turns them into digits. Of the services we have adapters for,
only Sarvam documents this choice. The page's own example mixes languages: "नौ आठ चार zero नौ पांच zero".

Models: `saaras:v4` (default) and `saaras:v3` (legacy). Price: INR 0.49 a minute, billed per second. Limit: 150 requests
a minute.

## Response

200:

```json
{"request_id": "…", "transcript": "नमस्ते, ठीक है", "language_code": "hi-IN",
 "words": [{"text": "नमस्ते,", "start": 0.1, "end": 0.52}, {"text": "ठीक", "start": null, "end": null}]}
```

Times are seconds from the start of the audio. Punctuation stays attached to the word. `start` and `end` are null
for a word that could not be timed; `SarvamSTT` leaves those words out. Errors look like the text-to-speech ones,
plus 503.

## What the live calls showed

The clip says "आपका कोड", a pause, then "472 है", in a synthetic voice.

| Mode | Text | Times of the number |
| --- | --- | --- |
| `verbatim` | आपका कोड चार सात दो है। | चार 1.592 to 2.066 s, सात 2.190 to 2.776, दो 3.077 to 3.453 |
| `transcribe` | आपका कोड 472 है। | 472 1.592 to 3.453 s |

- **`verbatim` times every spoken digit and shows how the number was read out.** `gemini-transcribe-1` gave the same
  clip one span for `472`. Whisper did the same with an English code, on another clip.
- It also shows the pause, from 1.011 to 1.592 s. Gemini counted that pause into the word before it.
- Both answers took under 0.3 s. This is one clip, so it says nothing about accuracy.

## Conflicts

None found. Our first assumption was that word timestamps date from 26 November 2026, and the changelog agrees. The older
`with_timestamps` field returns segments, not words, despite its `words` list; we do not use it.
