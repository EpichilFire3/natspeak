# Stack research for the 24-hour build (checked 24 Dec 2026)

**How to read this.** "Verified" means read from a repo, model card, package index or API response on the date above.
"Unverified" means a secondary source, my inference, or an estimate. **No model, package or command here was
installed or run**, so every speed, accuracy and quality statement is unverified.

## Summary of picks

| Decision | Pick | Fallback | Stretch |
| --- | --- | --- | --- |
| Alignment | torchaudio `MMS_FA` + `uroman`, on CPU | Native-script CTC (Hindi/Marathi wav2vec2, or Omnilingual ONNX) | AI4Bharat IndicConformer CTC |
| Speech to singing | WORLD-based signal route, vowel-on-beat | Same, plus PC-NSF-HiFiGAN resynthesis | SoulX-Singer (SVC polish, or SVS with mapped phonemes) |
| Benchmark TTS | `ai4bharat/indic-parler-tts` | `maya-research/maya2-native` | IndicF5, svara-tts |

---

## 1. Forced alignment

### Facts common to the CTC options
- torchaudio is in maintenance. Older docs say the alignment APIs "will be removed in 2.9"
  ([tutorial](https://docs.pytorch.org/audio/main/tutorials/forced_alignment_for_multilingual_data_tutorial.html)), but the
  [release notes](https://github.com/pytorch/audio/releases) for 2.10 say `forced_align` is **preserved**, and `MMS_FA`
  is still defined on `main`
  ([source](https://github.com/pytorch/audio/blob/main/src/torchaudio/pipelines/_wav2vec2/impl.py)). Both verified.
  Latest on PyPI: torch 2.16.0, torchaudio 2.11.1 (2.11 says it works with torch 2.11 and later).
- From 2.9, `torchaudio.load` goes through TorchCodec, which needs FFmpeg libraries. Load audio with `soundfile`
  (already a dependency) and pass tensors. (TorchCodec point: the tutorial page names the consolidation; the FFmpeg
  library requirement is from my background knowledge.)
- CPU wheels: `--index-url https://download.pytorch.org/whl/cpu`.
- CTC output is one frame per 20 ms, and CTC spikes tend to end words early. A 50 ms median is plausible but
  **I found no published Hindi or Marathi boundary-accuracy figure for any tool below.** Snap boundaries to the
  existing energy/voicing segmenter.
- The repo's synthetic voice is a buzz, so it cannot score a neural aligner. Use vendor character timestamps
  (ElevenLabs) as a proxy reference, or hand-label about 100 boundaries.

### A. torchaudio `MMS_FA` (pick)
- Code: torchaudio (BSD-2-Clause). Weights: MMS, **CC-BY-NC 4.0** (the docs' MMS bundle;
  the same family on [HF](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner) is tagged cc-by-nc-4.0).
- Hindi/Marathi: multilingual model over romanised text. Both are MMS languages; no accuracy figure found.
- CPU: yes. 1.26 GB download (verified), wav2vec2 300M-class. Expected faster than real time on 12 threads (unverified).
- Install: `torch torchaudio uroman`.
- Tokenising: Devanagari to Latin with [uroman](https://github.com/isi-nlp/uroman) (permissive licence with an
  acknowledgement clause; `pip install uroman`), then keep `a-z` and `'`. `romanize_string(..., rom_format=RomFormat.EDGES)`
  returns **source offsets**, which maps Latin letters back to aksharas and so gives syllable timings.
- Failure modes: digits and Latin abbreviations are dropped unless normalised to words first; romanisation may keep or
  drop a schwa differently from the speech; letter timings are not true phone timings.

### B. `ctc-forced-aligner` (MahmoudAshraf97)
- [Repo](https://github.com/MahmoudAshraf97/ctc-forced-aligner). Code BSD-2-Clause; default weights
  `mms-300m-1130-forced-aligner` CC-BY-NC 4.0 (2.5 GB repo, two copies of 1.26 GB).
- Same method as A with `uroman` built in (verified in `text_utils.py`); word or char output.
- Install from git only: needs torch, torchcodec, transformers, nltk, a C++ compiler. README lists FFmpeg as required.
- **Trap:** the PyPI package `ctc-forced-aligner` (1.0.2) is a different project
  ([deskpai](https://github.com/deskpai/ctc_forced_aligner), ONNX).
- Verdict: nothing A lacks for this job.

### C. Native-script CTC models
- Hindi [`theainerd/Wav2Vec2-large-xlsr-hindi`](https://huggingface.co/theainerd/Wav2Vec2-large-xlsr-hindi) (WhisperX's
  Hindi default; **no licence declared** on the card). Marathi
  [`sumedh/wav2vec2-large-xlsr-marathi`](https://huggingface.co/sumedh/wav2vec2-large-xlsr-marathi) (Apache-2.0, card
  reports 12.7% WER). Both have Devanagari character vocabularies with matras and virama (verified), so letter spans map
  straight to aksharas. About 1.26 GB each, `transformers` + torch, CPU.
- [WhisperX](https://github.com/m-bain/whisperX) (BSD-2-Clause, `whisperx` 3.8.6): `hi` has the default above; **no `mr`
  entry** (verified). It adds Whisper, VAD and diarisation that known text does not need. Skip.
- [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) (Meta, Apache-2.0 code and weights). A third-party
  [ONNX export of the 300M CTC model](https://huggingface.co/OpenVoiceOS-Model-Exports/omnilingual-asr-ctc-300m-onnx)
  is 1.3 GB (328 MB int8), has Devanagari characters in its token list (verified) and claims 10–15x real time on CPU
  (their claim). No torch needed, but you write the CTC alignment over its logits. Not evaluated for alignment anywhere
  I found. **The best licence-clean option to test second.**
- [IndicConformer 600M](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual): MIT, gated (auto-approve),
  ONNX encoder + CTC decoder, 2.6 GB. No official alignment tool; tokens are subword units (unverified), so word level.
- IndicWav2Vec: [repo](https://github.com/AI4Bharat/IndicWav2Vec) MIT; HF `ai4bharat/indicwav2vec-hindi` is gated
  (Apache-2.0, 1.26 GB). The `_v1_marathi` HF repo looks near-empty from outside (unverified behind the gate).

### D. Montreal Forced Aligner
- [MFA](https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner) MIT;
  [mfa-models](https://github.com/MontrealCorpusTools/mfa-models) has a **Hindi dictionary** (`hindi_cv`, CC BY 4.0) but in
  the first 300 releases I saw **no released Hindi acoustic model**, and nothing for Marathi. You would have to train one.
  It is also conda-based. Ruled out.

**Pick: A.** One model covers both languages, it is the documented standard route for forced alignment, and uroman
offsets give akshara-level timings. **Main risk:** boundary accuracy on Hindi/Marathi is unmeasured, and the weights are
non-commercial. Put the aligner behind the existing `Timing` contract so C can be swapped in.

---

## 2. Speech to singing

### Route 1: signal processing (pick)
Recipe (design advice, unverified until listened to):
1. Align; split each syllable into onset consonant, vowel, coda.
2. **Put the vowel onset on the beat**, not the syllable onset. Consonants sit just before the beat. This is the main
   fix for "sloppy" timing.
3. Keep consonants at about natural length; stretch only the steady middle of the vowel.
4. Do it in WORLD parameter space (`pyworld`, already installed): resample spectral envelope and aperiodicity along the
   time map, write a new F0 array from the notes, and **synthesise the whole phrase once** (no splicing, so no clicks).
   No separate time-stretcher is needed.
5. F0: notes hard-snapped with a 30–60 ms glide between them; optional 5–6 Hz vibrato on long notes; keep the source
   voiced/unvoiced mask, but voice the vowel fully.
6. Against mush: clip aperiodicity on stretched vowels, keep shifts within about 7 semitones of the speaking median by
   choosing the key to fit the voice, add loudness normalisation.

Tools:

| Job | Options (licence) | Notes |
| --- | --- | --- |
| Pitch tracking | `pyworld` Harvest/StoneMask (installed); [`rmvpe-onnx`](https://pypi.org/project/rmvpe-onnx/) (MIT, onnxruntime, no torch); [`torchfcpe`](https://github.com/CNChTu/FCPE) (MIT); [`torchcrepe`](https://github.com/maxrmorrison/torchcrepe) (MIT, slowest on CPU); [`swift-f0`](https://pypi.org/project/swift-f0/) (MIT) | The input is clean TTS and the output F0 is written by us, so the tracker only affects envelope analysis and voicing. Start with Harvest; switch to RMVPE if you hear octave or voicing errors. |
| Time stretch (only if not using WORLD) | [`python-stretch`](https://github.com/gregogiudici/python-stretch) (Signalsmith, MIT, cp311 wheel); [`pylibrb`](https://pypi.org/project/pylibrb/) 0.1.2 (Rubber Band, listed "GPLv2"; check "or later" before mixing with GPL-3; cp311 wheel); `pyrubberband` needs the rubberband binary (no sudo); `pedalboard` (GPL-3) | No `signalsmith-stretch` package on PyPI; the binding is `python-stretch`. |
| Neural resynthesis | [openvpi PC-NSF-HiFiGAN](https://github.com/openvpi/vocoders/releases) (44.1 kHz, takes mel **and F0**, built to shift pitch keeping formants; weights **CC BY-NC-SA**) | [Vocos](https://github.com/gemelo-ai/vocos) and [BigVGAN](https://github.com/NVIDIA/BigVGAN) (both MIT) take mel only, so they cannot apply a new pitch. |

Does neural beat WORLD after large shifts? The vendor claim for PC-NSF-HiFiGAN is NSF-HiFiGAN quality with
WORLD-like pitch shifting ([release notes](https://github.com/openvpi/vocoders/releases)). I found no independent
listening test. For a wanted robot sound, WORLD is enough; keep the vocoder as an A/B after the timing is right.

### Route 2: neural
| Model | Licence (code / weights) | Hindi? | Notes |
| --- | --- | --- | --- |
| [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) SVS (Feb 2026) | Apache-2.0 / Apache-2.0 | **No.** Phone set is Mandarin, Cantonese, English ARPAbet (verified in `phone_set.json`) | Takes phonemes, note durations, MIDI pitches, reference voice. Hindi mapped onto `en_` phones would probably sound foreign (untested). `model.pt` 2.8 GB; CUDA; pins torch 2.2.0. |
| SoulX-Singer-SVC (Mar 2026) | Apache-2.0 / Apache-2.0 | Says language-agnostic | Audio + F0 in, reference timbre. `model-svc.pt` 2.8 GB; CUDA. |
| [YingMusic-Singer-Plus](https://github.com/ASLP-lab/YingMusic-Singer-Plus) (2026) | repo licence not recognised by GitHub / CC BY 4.0 | No (Chinese, English) | Needs a sung melody clip, not MIDI; 13 GB repo. |
| [TCSinger 2](https://github.com/AaronZ345/TCSinger2) | MIT / you train them | No ready weights | README says to prepare your own checkpoint. |
| [AlignSTS](https://github.com/RickyL-2000/AlignSTS) (2023, speech-to-singing) | MIT / Google Drive | No (Mandarin data, unverified) | The only speech-to-singing code with weights I found; old stack. |
| [Seed-VC](https://github.com/Plachtaa/seed-vc) | GPL-3.0 / GPL-3.0 | Language-agnostic in principle | Zero-shot SVC, 44.1 kHz. **Repo is archived** (last push Apr 2025). |
| [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) | MIT / base weights MIT | Language-agnostic in principle | Needs per-voice training. |
| [YingMusic-SVC](https://huggingface.co/GiantAILab/YingMusic-SVC) | - / CC BY-NC 4.0 | unverified | |
| [Vevo2](https://huggingface.co/RMSnow/Vevo2) (community-visible repo) | - / CC BY-NC-ND 4.0 | unverified | |

I found no open singing-synthesis model for Hindi or Marathi.

Note on voice conversion: for this input the "guide vocal" from route 1 is already in the TTS voice. SVC is then a
naturalness polish pass, not a timbre transfer.

**Pick: route 1.** It works in any language, keeps exact timing and pitch, runs on the laptop, and the pieces are mostly
installed. About 10 hours is enough for a good hard-tuned result (my estimate). **Main risk:** long stretched vowels
sounding buzzy or static, and alignment errors putting consonants on the beat.

**Stretch goals, in order:** (1) PC-NSF-HiFiGAN resynthesis A/B; (2) SoulX-Singer-SVC on Kaggle over the route-1 output;
(3) SoulX-Singer SVS with a Devanagari to ARPAbet map. Timebox (2) and (3) to 2 hours each.

---

## 3. Open Indic TTS as benchmark subjects (Kaggle T4, 16 GB)

VRAM and speed are unverified unless a card states them.

| Model | Gated | Size | VRAM / speed | Control | Licence | Hi / Mr |
| --- | --- | --- | --- | --- | --- | --- |
| [indic-parler-tts](https://huggingface.co/ai4bharat/indic-parler-tts) | Yes (auto; accept on HF, needs token) | 3.8 GB | fits T4; speed unmeasured | Text description: **pitch, speaking rate, expressivity**, noise, reverb, named speakers; emotion prompts officially for Marathi but **not Hindi** | Apache-2.0 | Yes / Yes |
| [maya2-native](https://huggingface.co/maya-research/maya2-native) (Oct 2026) | No | ~5 GB | card: ~9.2 GB loading peak, 12 GB+ GPU | 20 voices, cloning, best-effort tags `[laughs] [whispers] [sad] [excited]`; no pitch or rate control found | Apache-2.0 (Mimi codec CC-BY-4.0) | Yes / Yes |
| [IndicF5](https://huggingface.co/ai4bharat/IndicF5) | Yes (auto) | 1.4 GB | fits T4 | Prosody follows the reference clip; F5 code has a `speed` argument (whether IndicF5's wrapper exposes it is unverified) | card says MIT; upstream F5-TTS weights are CC-BY-NC, so treat with care | Yes / Yes |
| [svara-tts-v1](https://huggingface.co/kenpath/svara-tts-v1) | No | 13 GB repo | ~3B Orpheus-style (unverified) | End tags `<happy> <sad> <anger> <fear> <clear>` | Apache-2.0 | Yes / Yes |
| [Veena](https://huggingface.co/maya-research/Veena) | No | 7.6 GB | card shows 4-bit loading | 4 speakers, sampling settings only | Apache-2.0 | Yes / **No Marathi** |
| [maya1](https://huggingface.co/maya-research/maya1) | No | 6.7 GB | | Voice descriptions and tags; English-focused (unverified) | Apache-2.0 | - |

Install friction:
- Parler: `pip install git+https://github.com/huggingface/parler-tts.git`, which pins `transformers==4.46.1`.
- Maya2: `pip install "maya3[server] @ git+https://github.com/MayaResearch/maya2-native"`; pins torch 2.8.0+cu128,
  transformers 5.6.2.
- IndicF5: `pip install git+https://github.com/ai4bharat/IndicF5.git`, Python 3.10 recommended.
- These pins conflict: **one notebook per model.**

**Pick: indic-parler-tts**, the only one with explicit pitch and rate control in both languages. **Risk:** gating needs a
Hugging Face login once, and description control is soft (measure it, which is what the probe does).

---

## Kaggle from the CLI

- Install: `uv tool install kaggle` (2.2.6, needs Python 3.11+).
- Auth ([docs](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)): `kaggle auth login` (OAuth), or a token from
  kaggle.com/settings/api in `KAGGLE_API_TOKEN` or `~/.kaggle/access_token`. New tokens start `KGAT_` (secondary source).
  `kaggle.json` is now "Legacy API Credentials".
- [`kernel-metadata.json`](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md):

```json
{
  "id": "<username>/<slug>",
  "title": "<title whose slug matches>",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_internet": "true",
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []
}
```

- Run: `kaggle kernels push -p DIR [--accelerator NvidiaTeslaT4] [-t SECONDS]`;
  `kaggle kernels status USER/SLUG`; `kaggle kernels output USER/SLUG -p out/` (`--file-pattern` to filter).
- One secondary report says API tokens lack a scope for watching live sessions; if `status` fails, poll `output`.
- GPUs ([docs](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md), "as of Sep 2026"):
  `NvidiaTeslaT4` (T4 x2, default), L4, L4X1, A100, H100, RtxPro6000, TPUs. Which of these a free account may use
  is unverified; assume **T4 x2**. P100 was retired on 15 Sep 2026 (secondary sources).
- Session limit 12 h CPU/GPU; GPU quota about 30 h/week (both from
  [secondary](https://fastero.com/blog/kaggle-notebooks) sources; check the account's quota page).
- **Phone verification is required** for GPU and internet (secondary sources, consistent).
- HF token for gated models: add it as a Kaggle secret, or private dataset; do not write it into the script.
  Whether secrets attach to API-pushed kernels is unverified.

## FFmpeg without sudo
- [`imageio-ffmpeg`](https://pypi.org/project/imageio-ffmpeg/) 0.8.2: wheel carries a static binary; path from
  `imageio_ffmpeg.get_ffmpeg_exe()`. Wrapper BSD-2-Clause. The bundled binary is a separate FFmpeg build, normally
  GPL because it includes x264 (build licence unverified). Calling it as a subprocess is fine for a GPL-3 project.
  No `ffprobe`.
- [`static-ffmpeg`](https://pypi.org/project/static-ffmpeg/) 3.0 (wrapper MIT): gives `ffmpeg` and `ffprobe`, downloads
  on first use.
- It supplies an executable, **not** the shared libraries TorchCodec wants.
- You may not need it: `soundfile`/libsndfile already reads and writes WAV, FLAC, OGG and MP3.

## Backing track in the browser
- **Pick: render drums and bass offline in Python** (numpy synthesis, same beat grid as the vocal), mix to one file plus
  optional stems, play with `<audio>` or an `AudioBufferSourceNode`. Sample-accurate sync by construction, testable,
  no new licence.
- For live pattern editing: [Tone.js](https://github.com/Tonejs/Tone.js) 15.1.22 (MIT) `Transport`; schedule the vocal
  and the pattern on the same clock. Raw Web Audio with `source.start(t)` also works with no dependency.
- Synthesise the drum sounds; do not ship third-party samples or existing songs' patterns.

## Things that differ from what we first assumed
- The repo already has two vendor-based aligners (ElevenLabs character times, Sarvam word times) besides the heuristic
  segmenter.
- The project log: 99 of 101 end-to-end checks pass; singing (`sing/`) not started; no git in this folder.
- `docs/licences.md` lists PyTorch as deliberately excluded; update it, and add the NC weight licences.
- `pip` is not on PATH; `uv` is.
