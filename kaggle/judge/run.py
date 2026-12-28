"""Independent judge: transcribe a private dataset of WAVs, language forced per item.

Engine "whisper": openai/whisper-large-v3 on every clip.
Engine "indic": AI4Bharat IndicConformer (per language, public MIT ONNX export by OpenVoiceOS) on hi, mr, gu.
"""
import gc
import glob
import json
import os
import subprocess
import sys
import time
import zlib

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu==1.32.0", "onnx-asr==0.13.0"],
               check=True)

# E402: these imports must come after the install above.
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # noqa: E402

T0 = time.time()
RUN_ID = "__RUN_ID__"
OUT = "/kaggle/working"
WHISPER = "openai/whisper-large-v3"
INDIC = "OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-{}-onnx"

found = [p for p in glob.glob("/kaggle/input/**/run_id.txt", recursive=True)
         if open(p).read().strip() == RUN_ID]
assert found, f"attached dataset is stale: no run_id.txt with {RUN_ID}"
ROOT = os.path.dirname(found[0])
items = [json.loads(x) for x in open(f"{ROOT}/manifest.jsonl", encoding="utf-8") if x.strip()]
engines = json.load(open(f"{ROOT}/engines.json"))
print("items", len(items), "engines", engines, flush=True)


def load_audio(path):
    x, sr = sf.read(f"{ROOT}/{path}", dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(axis=1))
    if sr != 16000:
        x = torchaudio.functional.resample(x, sr, 16000)
    return x.numpy().astype(np.float32)


def pieces(x):
    return [x[i:i + 30 * 16000] for i in range(0, max(len(x), 1), 30 * 16000)]


def looping(text):
    raw = text.encode()
    return len(raw) > 80 and len(raw) / len(zlib.compress(raw)) > 3.0


stats = {"clips": len(items), "models": {}}
fh = open(f"{OUT}/transcripts.jsonl", "w", encoding="utf-8")


def emit(name, subset, transcribe, load_s):
    gpu_s = audio_s = 0.0
    retried = 0
    for n, it in enumerate(subset):
        x = load_audio(it["path"])
        t = time.time()
        text, again = transcribe(x, it["language"].split("-")[0])
        gpu_s += time.time() - t
        audio_s += len(x) / 16000
        row = {"id": it["id"], "model": name, "text": text}
        if again:
            retried += 1
            row["retried_for_repetition"] = True
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if (n + 1) % 100 == 0:
            print(f"{name} {n + 1}/{len(subset)} {gpu_s:.0f}s", flush=True)
    fh.flush()
    stats["models"][name] = {
        "clips": len(subset), "audio_seconds": round(audio_s, 1), "model_load_seconds": round(load_s, 1),
        "transcribe_seconds": round(gpu_s, 1),
        "gpu_seconds_per_audio_minute": round(60 * gpu_s / max(audio_s, 1e-9), 2), "retried": retried,
    }
    print("STATS", name, json.dumps(stats["models"][name]), flush=True)


if "whisper" in engines:
    t = time.time()
    proc = AutoProcessor.from_pretrained(WHISPER)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(WHISPER, dtype=torch.float16).to("cuda").eval()

    def whisper(x, lang):
        kw = {"language": lang, "task": "transcribe", "num_beams": 1}

        def run(extra):
            out = []
            for part in pieces(x):
                feats = proc.feature_extractor(part, sampling_rate=16000, return_tensors="pt").input_features
                with torch.inference_mode():
                    ids = model.generate(feats.to("cuda", torch.float16), **kw, **extra)
                out.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
            return " ".join(out)

        text = run({})
        return (run({"no_repeat_ngram_size": 4}), True) if looping(text) else (text, False)

    emit(WHISPER, items, whisper, time.time() - t)
    del model
    gc.collect()
    torch.cuda.empty_cache()

if "indic" in engines:
    try:
        import onnx_asr
        import onnxruntime as ort

        ort.preload_dlls()
        for code in ("hi", "mr", "gu"):
            subset = [i for i in items if i["language"].startswith(code)]
            if not subset:
                continue
            t = time.time()
            repo = INDIC.format(code)
            path = snapshot_download(repo, local_dir=f"/tmp/indic-{code}", ignore_patterns=["*.int8.onnx"])
            providers = ort.InferenceSession(
                f"{path}/model.onnx", providers=["CUDAExecutionProvider"]).get_providers()
            print(code, "onnxruntime providers", providers, flush=True)
            assert providers[0] == "CUDAExecutionProvider", "IndicConformer would run on the CPU"
            asr = onnx_asr.load_model("nemo-conformer-ctc", path, providers=["CUDAExecutionProvider"])

            def indic(x, lang, asr=asr):
                return " ".join(asr.recognize(part, sample_rate=16000).strip() for part in pieces(x)), False

            emit(repo, subset, indic, time.time() - t)
    except Exception as e:  # noqa: BLE001 - keep the Whisper transcripts if the second engine breaks
        print("INDIC FAILED", repr(e)[:800], flush=True)
        stats["indic_error"] = repr(e)[:800]

fh.close()
stats["total_seconds"] = round(time.time() - T0, 1)
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
print("DONE", stats["total_seconds"], flush=True)
