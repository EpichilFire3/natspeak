"""Smoke kernel: prove GPU + internet and print what the image holds."""
import shutil
import subprocess
import sys
import urllib.request


def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"$ {cmd}\n{p.stdout}{p.stderr}", flush=True)


sh("nvidia-smi")
import torch  # noqa: E402
import torchaudio  # noqa: E402

print("python", sys.version.split()[0], "torch", torch.__version__, "torchaudio", torchaudio.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.device_count())
for p in ("/kaggle/working", "/tmp"):
    u = shutil.disk_usage(p)
    print(f"disk {p}: free {u.free / 1e9:.1f} GB of {u.total / 1e9:.1f} GB")
sh("free -g; nproc")
sh("pip list 2>/dev/null | grep -i -E '^(transformers|faster.whisper|ctranslate2|soundfile|"
   "librosa|uroman|onnxruntime|nemo|huggingface|pyarrow|jiwer) '")
for url in ("https://huggingface.co/api/datasets/google/fleurs",
            "https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/dictionary.txt"):
    try:
        print("internet OK", url, urllib.request.urlopen(url, timeout=30).status)
    except Exception as e:  # noqa: BLE001
        print("internet FAIL", url, repr(e))
