# Groq speech-to-text (Whisper)

**Status: verified on 2026-12-24** with three calls (request, answer with words and segments, limit headers). The
wrong-key answer was seen live too. The pilot then used the day's 100 requests on clips in all four languages. Every other
error comes from the documentation only.

| Page | Fetched |
| --- | --- |
| https://console.groq.com/docs/speech-to-text.md | 2026-12-24 |
| https://console.groq.com/docs/model/whisper-large-v3.md | 2026-12-24 |
| https://console.groq.com/docs/rate-limits.md | 2026-12-24 |
| https://console.groq.com/docs/errors.md | 2026-12-24 |

## Request

`POST https://api.groq.com/openai/v1/audio/transcriptions`, multipart form, header `Authorization: Bearer <key>`.

| Field | Value we send | Notes |
| --- | --- | --- |
| `file` | 16-bit WAV | Also flac, mp3, mp4, mpeg, mpga, m4a, ogg, webm. 25 MB on the free tier. Resampled to 16 kHz mono |
| `model` | `whisper-large-v3` | Or `whisper-large-v3-turbo`. Groq gives word error rates of 10.3% and 12%, not per language |
| `language` | `hi`, `mr`, `gu`, `en` | ISO 639-1, so Indian English cannot be asked for. The page says only "multilingual" |
| `response_format` | `verbose_json` | Needed for times |
| `timestamp_granularities[]` | `word` and `segment` | Sent twice. With `word` alone, `segments` is null |
| `temperature` | `0` | Whisper may still raise it by itself: we saw 0.2 in an answer |
| `prompt` | only if asked | Up to 224 tokens; steers spelling. Never use it when checking whether something was audible |

## Response

```json
{"task": "transcribe", "language": "English", "duration": 6.82, "text": " The code is 472.",
 "words": [{"word": "472.", "start": 4.14, "end": 6.48}],
 "segments": [{"id": 0, "start": 0, "end": 6.5, "text": " The code is 472.", "avg_logprob": -0.17,
               "compression_ratio": 1.1, "no_speech_prob": 0.01, "temperature": 0}],
 "x_groq": {"id": "req_…"}}
```

(Shortened; the segment's values are illustrative.) `language` is an English name, not a code. The documentation has
no example of `words`.

Errors: `{"error": {"message", "type", "code"}}`. A wrong key is 401 `invalid_api_key`. The documentation's list of
error fields leaves out `code`.

## Price and limits

| Model | USD per hour | Requests per minute | Requests per day | Audio seconds per hour / day |
| --- | --- | --- | --- | --- |
| `whisper-large-v3` | 0.111 | 10 | 100 | 1,800 / 7,200 |
| `whisper-large-v3-turbo` | 0.04 | 10 | 100 | 1,800 / 7,200 |

- Every request is billed as at least 10 seconds, so a 3-second clip costs INR 0.029 on `whisper-large-v3`.
- The live header `x-ratelimit-limit-requests: 100` confirms the daily limit. After two requests it gave a reset time
  of 28m48s, which suggests that one request comes back every 14.4 minutes.
- **100 a day is the real constraint for a benchmark.** The two models are listed with separate limits.

## Friction for our use case

| Finding | Evidence |
| --- | --- |
| A spoken code comes back as one word with one time span | "four, seven, two" became `472.` from 4.14 to 6.48 s, so single digits cannot be timed |
| There is no switch to keep numbers as spoken | None in the documentation. "nine thirty" became `9.30` |
| Whisper invents words, and sounds sure | `fixtures/hindi_question.wav` is a synthetic test signal, not speech. `whisper-large-v3` heard "मामासे मामासे मामासे" with `no_speech_prob` 0.10 and `avg_logprob` -0.17. Turbo heard "मामे मामे" |
| Whose limits are listed | The page calls them "base limits for the Developer plan", yet our key without a paid plan that we know of has the same 100 a day |

## Adapter choices

- The clip is always sent as mono 16-bit WAV, because our own files hold 32-bit floats.
- `Transcript.language` is the language we asked for. Groq's own guess is in the raw answer.
- Groq says 5xx answers are free. We still count them as spent.
