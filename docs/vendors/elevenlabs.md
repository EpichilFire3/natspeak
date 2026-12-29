# ElevenLabs text-to-speech with timings

**Status: verified on 2026-12-24** by the live probe (`data/probe/findings.md`) on `eleven_v3` and `eleven_v4` in
Hindi, Marathi, Gujarati and English, one voice, `21m00Tcm4TlvDq8ikWAM`. `eleven_v4_turbo` had one earlier Gujarati call.
Readings below are one take each, transcribed by a recogniser, not yet heard by a person.

## What the probe found

| Topic | Seen on 2026-12-24 |
| --- | --- |
| `speed` | 200 and no effect on v4 (0.7, 1.2; 16 clips); no measurable effect on v3 (0.7 to 1.2; 32 clips, a weaker result: see the next row) |
| Clip endings | **37 of 113 v3 clips stop at speaking level with no decay** (0 of 80 on v4). Transcripts of the checked ones reach the last word; not listened to |
| `previous_text`, `next_text` | **v3 refuses them**: 400 `unsupported_model`, "not yet supported". v4 accepts them (1 call); effect not measured |
| `seed` | v3: two requests with `seed: 7` gave different audio (2 of 2 pairs). v4 seed not retested |
| Punctuation | Per-language median pause for comma, stop, ellipsis, dash: 0.28 to 1.05 s (v3; stop and ellipsis 0.50 to 1.05), 0.26 to 0.65 s (v4); 1 or 2 clips per language. A line break does little |
| Timings | Character times on every answer (193 of 193) |
| Readings, v4 | Hindi, Marathi, Gujarati: 48 of 51 one-value sentences correct, 3 with the clock word doubled. Indian English: 13 of 20; dates read month first in 6 of 6 (`09/01/2027` as "September first"), `₹3,07,500` as "three hundred seven thousand" |
| Readings, v3 | 7 of 24 correct, 8 odd, 9 wrong. `09/01/2027` wrong in all four languages |
| `apply_text_normalization: "on"` | v4: 200, and the same reading on 10 of 10 misread items. Not tried on v3 |
| `language_code: "en-IN"` | v4 **refuses it**: 400 `unsupported_language`, "Model 'eleven_v4' does not support language_code 'en-IN'" (1 request). Send `en` |
| Latency | Median 1.4 s (v3), 1.7 s (v4) for one short sentence |

| Page | Fetched |
| --- | --- |
| https://elevenlabs.io/docs/api-reference/text-to-speech/convert-with-timestamps.md | 2026-12-18 |
| https://elevenlabs.io/docs/overview/models.md | 2026-12-18 |
| https://elevenlabs.io/docs/overview/capabilities/text-to-speech/best-practices.md | 2026-12-18 |
| https://elevenlabs.io/docs/overview/capabilities/text-to-speech/eleven-v4.md | 2026-12-18 |
| https://elevenlabs.io/docs/api-reference/text-to-speech/v-1-text-to-speech-voice-id-stream-input.md | 2026-12-18 |
| The first four pages above, again | 2026-12-24 |
| https://elevenlabs.io/docs/eleven-api/guides/how-to/text-to-speech/request-stitching.md | 2026-12-24 |
| https://elevenlabs.io/docs/eleven-api/resources/errors.md | 2026-12-24 |
| https://elevenlabs.io/docs/changelog/2026/12/21.md | 2026-12-24 |

The Eleven v3 capability page returned 403, so we have not read it.

## Request

`POST https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps?output_format=wav_24000`, JSON body,
header `xi-api-key` (shown in the best-practices examples; the reference page leaves it out).

| Field | Notes |
| --- | --- |
| `text` (required) | `eleven_v3` takes up to 5,000 characters, `eleven_v4` 100,000 |
| `model_id` | Default `eleven_multilingual_v2`; we send the request's model |
| `language_code` | ISO 639-1, so `hi`, `mr`, `gu` or `en`. The reference says a code the model does not support is ignored; `eleven_v4` answered 400 to `en-IN` (see Conflicts) |
| `previous_text`, `next_text` | Context for the delivery, not spoken. See "v3 and v4" |
| `voice_settings` | `stability`, `similarity_boost`, `style`, `use_speaker_boost`, `speed`, `clone_strength` |
| `seed`, `apply_text_normalization`, and others | See the reference |

`output_format` includes `wav_24000`, `pcm_24000` and `mp3_44100_128` (the default). 44.1 kHz WAV and PCM need the Pro
plan.

## Response

200: `audio_base64`, `alignment` and `normalized_alignment`. Each alignment may be null and holds three lists of equal
length: `characters`, `character_start_times_seconds`, `character_end_times_seconds`. `alignment` follows the
original text, so we use it and ignore the normalised one.

A live answer has a fourth field, `quality_check`, which was null and is not documented.

Errors: 422 is `{"detail": [{"loc", "msg", "type"}]}`. All others are `{"detail": {"type", "code", "message", "status",
"request_id", "param"}}`. A wrong key is 401 with code `unauthorized` (seen live; it has no `param`).

## v3 and v4

The request has the same shape, so one adapter serves `eleven_v3`, `eleven_v4` and `eleven_v4_turbo`. All three list
Hindi, Marathi, Gujarati and English.

| | `eleven_v3` | `eleven_v4`, `eleven_v4_turbo` |
| --- | --- | --- |
| Voice settings | All | Stability, similarity, and clone strength for professional clones. No style or speed |
| `speed` | No measurable effect (probe, 2026-12-24) | **Accepted and ignored**: see below |
| `previous_text`, `next_text`, request ids | "Request stitching is not available"; the text fields are refused with 400 (probe) | Not excluded, so probably available |
| Pauses | No `<break>`: tags and punctuation | The same |
| Pronunciation | | IPA between slashes in the text |
| USD per 1,000 characters | 0.08 | 0.08, and 0.04 for turbo |

**`speed` on v4.** One Hindi sentence with `seed: 7`, with and without `speed: 0.7`: both answers were 200, 2.48 s
long, with identical character times. Nothing in the answer says the setting was dropped. The two waveforms differ
(correlation -0.11), so the same seed did not reproduce the audio. That was one pair; the probe then found no effect at 0.7
and 1.2 over 16 clips. It did not repeat the seed on v4.

**Digits have their own times.** In "आपका कोड 472 है।" the alignment gives `4` 0.96 to 1.36 s, `7` 1.36 to 1.76 s and
`2` 1.76 to 1.92 s. The adapter's word times merge them into one word, so read the raw answer for single digits. The last entry can end after the audio does (2.56 s in a 2.48 s clip).

## Conflicts

| Topic | One side | Other side |
| --- | --- | --- |
| Newest model | Our first assumption was to build on `eleven_v3` | The docs recommend `eleven_v4`, which the adapter now lists |
| `speed` | best-practices: 0.7 to 1.2, with no model named. The API reference lists it for every model | The v4 page says v4 has no speed slider, and a live call agrees. Nothing we read confirms `speed` on v3, and the probe saw no effect there |
| `<break>` | Our first assumption was that v3 and v4 do not support it | Agrees (best-practices) |
| `stream-input` and v3 | Our first assumption was that v3 is not supported there | The WebSocket page we read does not mention v3 either way |
| Marathi | | Listed for v3 and v4 |
| Unsupported `language_code` | The reference says it is ignored | `eleven_v4` refused `en-IN` with 400 `unsupported_language` on 2026-12-24 (1 request). Other codes and models not tried |

## Adapter choices

- Word times run from the first to the last character of the word. Spaces and punctuation belong to no word.
- The whole alignment is matched against the whole text. A word with fewer than half its characters matched is placed
  between its neighbours and marked `interpolated`.
- If the alignment is unusable, we keep the audio, with no timings and a note in `error_detail`.
- We refuse `ulaw`, `alaw` and `opus` formats before sending, because we cannot be sure of decoding them.
- One entry is one code point: `क` and `ा` came separately. The adapter also accepts a letter with its marks.
- With voice `default` we use `21m00Tcm4TlvDq8ikWAM`, the voice in the reference's examples. Free accounts cannot use
  library voices through the API, so set a voice you own if this one is refused.
