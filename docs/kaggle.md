# Running jobs on Kaggle

Measured on 24 Dec 2026 with Kaggle CLI 2.2.6.

## Commands

```bash
python3 scripts/kaggle_run.py run kaggle/smoke                 # about 1 min: GPU, internet, versions
python3 scripts/kaggle_run.py run kaggle/norms --timeout 4500  # about 45 min on a T4
uv run --no-project --with numpy python kaggle/norms/analyse.py out/kaggle/va-prosody-norms data/norms
python3 scripts/kaggle_run.py judge --audio-dir DIR --manifest DIR/manifest.jsonl [--out FILE] [--engines indic]
python3 scripts/kaggle_run.py quota
```

`kaggle_run.py` is stdlib only, so it does not touch the project environment. It pushes, polls every 30 s,
downloads the output and the log to `out/kaggle/<slug>/` (**the folder is wiped first**), prints the log tail and
the quota, and exits non-zero unless the kernel completed.

### Judge input and output

`manifest.jsonl`: one `{"id", "path", "language"}` per line; `path` is relative to `--audio-dir` or absolute,
`language` is `hi-IN`, `mr-IN`, `gu-IN` or `en-IN`. An optional `text` field is the reference: it stays on the
local machine and makes the command print word error rate (punctuation stripped, native digits mapped to ASCII; digits
against number words still counts as an error). Output `transcripts.jsonl`: `{"id", "model", "text"}`, **one row
per clip per model**, so filter by `model` before scoring. `stats.json` has timings.

| Engine (`--engines`, default both) | Model | Clips | GPU s per audio minute | Load |
| --- | --- | --- | --- | --- |
| `whisper` | `openai/whisper-large-v3`, greedy, language forced; a looping output is redone with `no_repeat_ngram_size=4` and marked `retried_for_repetition` | all | about 24 | 25 to 30 s |
| `indic` | AI4Bharat IndicConformer 120M per language, CTC, `OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-{hi,mr,gu}-onnx` | hi, mr, gu (no English) | about 0.5 | 5 to 9 s each |

- `--engines indic` adds the second opinion to audio Whisper has already transcribed, at almost no GPU cost.
- The ONNX files are a **third-party export** (OpenVoiceOS, declared MIT, converted from
  `ai4bharat/indicconformer_stt_*_hybrid_ctc_rnnt_large`). AI4Bharat's own repositories are gated and `HF_TOKEN`
  was empty. We did not check the export against the original weights.
- It runs on `onnxruntime-gpu==1.32.0` (CUDA 13, matches the image) with `onnx-asr==0.13.0`, in the same kernel
  as Whisper. The kernel refuses to run it on the CPU. If it fails, the Whisper rows are still written and
  `stats.json` gets `indic_error`, so check that both models are in the output.
- Only the CTC head is exported.

#### Measured on 34 FLEURS dev clips (8 per language chosen because the reference has digits)

| WER | hi-IN (12 clips) | mr-IN (11) | gu-IN (11) |
| --- | --- | --- | --- |
| whisper-large-v3 | 27.8% | 82.4% | 55.9% |
| IndicConformer | 21.5% | 24.7% | 22.7% |

FLEURS may or may not have been in IndicConformer's training data (not checked), and 34 clips is a small sample.

How numbers are written (reference digit tokens reproduced as the same digits: hi / mr / gu):

- Whisper, 17 of 18 / 2 of 14 / 4 of 9. Hindi: nearly always digits. Marathi and Gujarati: digits or words, and
  sometimes wrong or garbled (19,500 came out as 1,500; one Gujarati clip looped on zeros).
- IndicConformer, 0 of 18 / 4 of 14 / 0 of 9. Hindi: always words, in correct forms (उन्नीस हज़ार पाँच सौ, चौदह सौ,
  इकतालीस). Gujarati: words for most, but where it emits digits they were wrong (1755 as ૭૫, 4892 as ૪૮).
  Marathi: mixes words and Devanagari digits, with errors (40 as ४४, 19,500 as १९०५०, 14 as ४).

So **neither model alone is a reliable judge of a spoken value in Marathi or Gujarati**. Score values only after
normalising digits and number words to one form, count a value as heard if two of the three recognisers have it,
report each model separately, and listen to the disagreements.

- The private dataset `va-judge-audio` is created on first use and versioned after that (old versions deleted).
  Run one judge at a time, or pass `--dataset` with another slug. Two runs also share the kernel slug.
- Each batch carries a run id that the kernel checks, so a stale dataset fails loudly and is never scored.

## Writing a new kernel

A folder under `kaggle/` with a script and `kernel-metadata.json` (copy `kaggle/smoke/`). Fields that mattered:

| Field | Value |
| --- | --- |
| `id` | `__USER__/<slug>`; the harness fills in the token's user |
| `title` | the same as the slug |
| `kernel_type` / `code_file` | `script`, one file |
| `is_private`, `enable_gpu`, `enable_internet` | `true` |
| `machine_shape` | `NvidiaTeslaT4` (also passed as `--accelerator`) |
| `dataset_sources` | set by the harness for the judge |

A script kernel uploads one file. A line `# __INCLUDE__ <repo file> as NAME` is replaced by the file's text as a
string, so repo code can be `exec`'d inside the kernel (`ruff` then reports NAME as undefined; expected).

## Auth

`KAGGLE_API_TOKEN` in `.env`, passed to the CLI through its environment (`kaggle config view` then shows
`auth_method: ACCESS_TOKEN`). No `kaggle.json`, no login. The token is never printed. Phone verification is in
place: GPU and internet both work.

## What a session gives (from the smoke kernel)

2 x Tesla T4 (15 GB each; code here uses one), 4 CPUs, 31 GB RAM, 21 GB in `/kaggle/working`, a large `/tmp`,
Python 3.13.16, torch 2.11.0+cu130, torchaudio 2.11.0, transformers 5.20.2, soundfile, pyarrow, librosa.
Not installed: uroman, faster-whisper, silero-vad (pip install at run time works). `google/fleurs` downloads
without a token.

## Limits and timings

- Weekly quota: 30 GPU-hours, 20 TPU-hours; `refreshAt` 2026-12-26 00:00 UTC. `kaggle quota` prints it.
- `-t` (the harness `--timeout`) limits the run; queueing did not count and was under 30 s every time.
- A trivial kernel takes about 1 minute from push to output; a judge of a few dozen clips, 3 to 6 minutes.
- Norms kernel: 2,650 s on a T4 for about 35 hours of audio (alignment plus Silero VAD on the CPU).
- GPU used by this work on 24 Dec: about 1.7 hours of the 30 (the account total also has other runs).
- Logs are empty while a kernel runs (`kaggle kernels logs REF -f` streams; not used by the harness). Partial
  files in `/kaggle/working` are downloadable after a failure.
- The CLI's `logs` output is a JSON list of `{stream_name, time, data}`; `time` is seconds of kernel time.

## What failed

- `Maximum batch GPU session count of 2 reached`: the limit is per account and shared by every run. The harness
  retries the push every 60 s for up to an hour.
- Whisper large-v3 with `return_timestamps="word"` in the transformers pipeline ran a T4 out of memory
  (13.8 GB allocated) on the first clip. The exception kept the memory, so the fallback failed too. Fixed by
  dropping word times. If they are needed, align the transcript with MMS_FA as `kaggle/norms/run.py` does.
- First norms run: the energy silence threshold fell below the noise floor in recordings with under about
  30 dB of range, so almost no pauses were found there. Fixed by using Silero VAD and by dumping alignments so
  statistics can be redone without the GPU.
- Second norms run: an edit dropped functions; the kernel died in 30 s. `ruff check --select F` on `kaggle/`
  before pushing would have caught it.
