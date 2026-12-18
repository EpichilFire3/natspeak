# Architecture

voice-ai takes speech from any text-to-speech vendor, finds where each word and syllable falls, applies the prosody asked for in the markup, and checks the result. Everything runs on a CPU.

```mermaid
flowchart LR
  M["Marked-up text"] --> P["warp.markup<br/>plain text + tags"]
  P -->|plain text| C{"cache<br/>replay / record / live"}
  C <--> V["providers<br/>Sarvam, ElevenLabs, Chirp,<br/>espeak, synthetic"]
  C -->|WAV| T["timing<br/>words, syllables, nuclei"]
  P -->|plain text| T
  C -->|WAV| W["warp.apply<br/>WORLD or PSOLA"]
  T --> W
  P -->|tags| W
  W --> Q["quality<br/>clicks, loudness, accuracy"]
  C -->|WAV| A["analysis probe<br/>capabilities.json, charts"]
  G["cost guard"] -.-> C
```

## How the parts meet

- **Contracts** (`contracts/`) hold every data shape and protocol. Modules exchange these, never each other's internals. [INTERFACES.md](../INTERFACES.md) lists the functions.
- **Cache.** A clip is keyed by a hash of provider, model, voice, text, language, parameters, format and adapter version. The default mode, `replay`, never touches the network: a missing clip is an error that names its hash.
- **Timing.** Three aligners give the same `Timing`: ElevenLabs' own character times, Sarvam speech-to-text word times, and an offline segmenter. The syllable rules in `text/` supply how many vowels to expect.
- **Warp.** All tags become one time map and one pitch curve, so the audio is resynthesised once. Pauses are inserted afterwards as silence.
- **Quality.** The checks take plain arrays and target values, so singing can reuse them with note pitches and onsets as targets.

## Why a synthetic provider

It builds speech-like audio from a script, so the exact time of every word, syllable and vowel is known. That gives the aligner, the probe and the warp a ground truth to be scored against with no API key. It is much simpler than real speech, so good scores on it show that the code is right, not that it will do as well on a vendor's voice.
