"""Independent judge: transcribe a private dataset of WAVs with whisper-large-v3, language forced per item."""
import glob
import json
import os
import time

import soundfile as sf
import torch
import torchaudio
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

T0 = time.time()
RUN_ID = "__RUN_ID__"
MODEL = "openai/whisper-large-v3"
OUT = "/kaggle/working"

found = [p for p in glob.glob("/kaggle/input/**/run_id.txt", recursive=True) if open(p).read().strip() == RUN_ID]
assert found, f"attached dataset is stale: no run_id.txt with {RUN_ID}"
ROOT = os.path.dirname(found[0])
items = [json.loads(x) for x in open(f"{ROOT}/manifest.jsonl", encoding="utf-8") if x.strip()]
print("items", len(items), flush=True)

proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
asr = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer,
               feature_extractor=proc.feature_extractor, dtype=torch.float16, device=0)
load_s = time.time() - T0
print(f"model ready {load_s:.0f}s", flush=True)

gpu_s, audio_s, no_words = 0.0, 0.0, 0
with open(f"{OUT}/transcripts.jsonl", "w", encoding="utf-8") as fh:
    for n, it in enumerate(items):
        x, sr = sf.read(f"{ROOT}/{it['path']}", dtype="float32", always_2d=True)
        x = torch.from_numpy(x.mean(axis=1))
        if sr != 16000:
            x = torchaudio.functional.resample(x, sr, 16000)
        x = x.numpy()
        audio = len(x) / 16000
        kw = {"language": it["language"].split("-")[0], "task": "transcribe"}
        extra = {"chunk_length_s": 30} if audio > 30 else {}
        t = time.time()
        try:
            r = asr({"raw": x, "sampling_rate": 16000}, return_timestamps="word", generate_kwargs=kw, **extra)
        except Exception as e:  # noqa: BLE001 - keep the text even if word timing fails
            no_words += 1
            if no_words <= 3:
                print("word timestamps failed:", repr(e)[:300], flush=True)
            r = asr({"raw": x, "sampling_rate": 16000}, return_timestamps=audio > 30, generate_kwargs=kw, **extra)
            r.pop("chunks", None)
        gpu_s += time.time() - t
        audio_s += audio
        row = {"id": it["id"], "model": MODEL, "text": r["text"].strip()}
        if r.get("chunks"):
            row["words"] = [{"word": c["text"].strip(), "start": c["timestamp"][0], "end": c["timestamp"][1]}
                            for c in r["chunks"]]
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(items)} {gpu_s:.0f}s", flush=True)

stats = {"model": MODEL, "clips": len(items), "audio_seconds": round(audio_s, 1), "model_load_seconds": round(load_s, 1),
         "transcribe_seconds": round(gpu_s, 1), "gpu_seconds_per_audio_minute": round(60 * gpu_s / max(audio_s, 1e-9), 2),
         "clips_without_word_times": no_words}
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
print("STATS", json.dumps(stats), flush=True)
