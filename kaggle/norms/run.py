"""Align read speech with MMS_FA and dump words, frame energy and Silero VAD.

analyse.py does the statistics.
"""
import gzip
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import unicodedata

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uroman"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "silero-vad"], check=True)

# E402: these imports must come after the installs above.
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
import uroman  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from silero_vad import load_silero_vad  # noqa: E402

# __INCLUDE__ src/voice_ai/text/spoken.py as SPOKEN_SRC
spoken = {"__name__": "spoken"}
exec(SPOKEN_SRC, spoken)  # noqa: F821 - kaggle_run.py fills it in from the line above

T0 = time.time()
random.seed(7)
OUT = "/kaggle/working"
LIMIT_S = {"en-IN": 14 * 60}      # alignment time cap per language
DEFAULT_LIMIT_S = 12 * 60
SPEAKER_CAP = 100                 # utterances per Common Voice speaker
CV_FILES = 3
SR = 16000
LANGS = {"hi-IN": ("hi_in", "hin"), "mr-IN": ("mr_in", "mar"), "gu-IN": ("gu_in", "guj"),
         "en-IN": (None, "eng")}

dev = torch.device("cuda")
bundle = torchaudio.pipelines.MMS_FA
model = bundle.get_model(with_star=True).to(dev).eval()
DICT = bundle.get_dict(star="*")
UR = uroman.Uroman()
print("model ready", round(time.time() - T0), "s", flush=True)

COMMA = set(",，、")
SENT = set(".?!।॥|…")
DIGIT = re.compile(r"[0-9०-९૦-૯]")


def is_punct(c):
    return unicodedata.category(c)[0] in "PS" or c == "|"


def tokenise(text):
    """-> [{'w': word, 'after': punctuation that follows, 'before': punctuation that leads}]"""
    out = []
    pending = ""
    for tok in text.split():
        i, j = 0, len(tok)
        while i < j and is_punct(tok[i]):
            i += 1
        while j > i and is_punct(tok[j - 1]) and tok[j - 1] not in "%$₹°":
            j -= 1
        core = tok[i:j]
        if not core:
            if out:
                out[-1]["after"] += tok
            else:
                pending += tok
            continue
        out.append({"w": core, "before": pending + tok[:i], "after": tok[j:]})
        pending = ""
    return out


def boundary_class(a, b):
    p = set(a["after"])
    if p & COMMA:
        return "comma"
    if p & SENT:
        return "sentence"
    if p or b["before"]:
        return "other"
    return "none"


def verbalise(word, lang):
    """Spoken form of a token holding digits, or None."""
    plain = "".join(str(unicodedata.digit(c)) if DIGIT.match(c) else c for c in word)
    parts = re.findall(r"\d[\d,]*(?:\.\d+)?|[^\d]+", plain)
    said = []
    try:
        for p in parts:
            if p[0].isdigit():
                p = p.replace(",", "")
                if "." in p:
                    said.append(spoken["number"](p, lang))
                else:
                    n = int(p)
                    said.append(spoken["cardinal"](n, lang, year=len(p) == 4 and 1100 <= n <= 2099))
            elif p.strip("-–:/"):
                said.append(p.strip("-–:/"))
    except Exception:  # noqa: BLE001
        return None
    return " ".join(said) or None


def romanise(text, lcode):
    r = UR.romanize_string(unicodedata.normalize("NFC", text), lcode=lcode).lower()
    return "".join(c for c in r if c in DICT and c not in "-*")


def syllables(rom, lcode):
    groups = len(re.findall(r"[aeiou]+" if lcode != "eng" else r"[aeiouy]+", rom))
    if lcode == "eng" and groups > 1 and re.search(r"[^aeiouyl]e$", rom):
        groups -= 1
    return max(groups, 1)


@torch.inference_mode()
def align(x, words_tokens):
    wave = torch.from_numpy(x).to(dev).unsqueeze(0)
    emission, _ = model(wave)
    flat = [DICT[c] for w in words_tokens for c in w]
    if len(flat) >= emission.shape[1]:
        return None
    targets = torch.tensor([flat], dtype=torch.int32, device=dev)
    ali, scores = torchaudio.functional.forced_align(emission, targets, blank=0)
    spans = torchaudio.functional.merge_tokens(ali[0], scores[0].exp())
    if len(spans) != len(flat):
        return None
    sec = len(x) / emission.shape[1] / SR
    out, i = [], 0
    for w in words_tokens:
        s = spans[i:i + len(w)]
        i += len(w)
        out.append({"start": s[0].start * sec, "end": s[-1].end * sec, "last_start": s[-1].start * sec,
                    "first_end": s[0].end * sec, "score": sum(t.score for t in s) / len(s), "n": len(w)})
    return out


def fleurs(cfg):
    for split in ("train", "dev"):
        tsv = hf_hub_download("google/fleurs", f"data/{cfg}/{split}.tsv", repo_type="dataset",
                              local_dir="/tmp/fl")
        tar = hf_hub_download("google/fleurs", f"data/{cfg}/audio/{split}.tar.gz", repo_type="dataset",
                              local_dir="/tmp/fl")
        root = f"/tmp/fl/x/{cfg}"
        with tarfile.open(tar) as t:
            t.extractall(root, filter="data")
        os.remove(tar)
        with open(tsv, encoding="utf-8") as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                path = f"{root}/{split}/{f[1]}"
                if os.path.exists(path):
                    yield {"id": f"{split}/{f[1]}", "text": f[2], "path": path, "speaker": None,
                           "split": split}


def common_voice_india():
    for i in range(CV_FILES):
        p = hf_hub_download("WillHeld/india_accent_cv", f"data/train-{i:05d}-of-00034.parquet",
                            repo_type="dataset", local_dir="/tmp/cv")
        t = pq.read_table(p, columns=["client_id", "sentence", "accents", "up_votes", "down_votes", "audio"])
        for r in t.to_pylist():
            if "India" in (r["accents"] or "") and int(r["up_votes"] or 0) > int(r["down_votes"] or 0):
                yield {"id": r["audio"]["path"], "text": r["sentence"], "bytes": r["audio"]["bytes"],
                       "speaker": r["client_id"], "split": "train"}
        os.remove(p)


def load(item):
    x, sr = sf.read(item.get("path") or io.BytesIO(item["bytes"]), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        x = torchaudio.functional.resample(torch.from_numpy(x).to(dev), sr, SR).cpu().numpy()
    return x


def frame_db(x):
    """Energy in dB over 20 ms windows every 10 ms."""
    hop, win = SR // 100, SR // 50
    pad = np.pad(x.astype(np.float64), (win // 2, win))
    c = np.concatenate(([0.0], np.cumsum(pad ** 2)))
    start = np.arange(len(x) // hop + 1) * hop
    return 10 * np.log10(np.maximum(c[start + win] - c[start], 0) / win + 1e-10)


vad = load_silero_vad()


@torch.inference_mode()
def speech_probs(waves):
    """Silero speech probability per 32 ms chunk, batched on the CPU."""
    n = max((len(x) + 511) // 512 for x in waves)
    batch = torch.zeros(len(waves), n * 512)
    for i, x in enumerate(waves):
        batch[i, :len(x)] = torch.from_numpy(x)
    vad.reset_states()
    p = torch.stack([vad(batch[:, k * 512:(k + 1) * 512], SR).reshape(-1) for k in range(n)], dim=1)
    return [p[i, :(len(x) + 511) // 512].numpy() for i, x in enumerate(waves)]


os.makedirs(f"{OUT}/judge_proof", exist_ok=True)
proof, info = [], {}
dump = gzip.open(f"{OUT}/aligned.jsonl.gz", "wt", encoding="utf-8", compresslevel=6)


def flush(pending):
    if not pending:
        return
    for (row, _), p in zip(pending, speech_probs([x for _, x in pending]), strict=False):
        row["vad"] = [int(v) for v in np.round(p * 100)]
        dump.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    pending.clear()


for lang, (cfg, lcode) in LANGS.items():
    t_dl = time.time()
    items = list(fleurs(cfg) if cfg else common_voice_india())
    print(lang, "items", len(items), "download", round(time.time() - t_dl), "s", flush=True)
    if cfg:
        take = {"hi-IN": 4, "mr-IN": 3, "gu-IN": 3}[lang]
        for k, it in enumerate(
                sorted((i for i in items if i["split"] == "dev"), key=lambda i: i["id"])[:take]):
            name = f"{lang[:2]}-{k}.wav"
            sf.write(f"{OUT}/judge_proof/{name}", load(it), SR, subtype="PCM_16")
            proof.append({"id": name[:-4], "path": name, "language": lang, "text": it["text"]})
    random.shuffle(items)
    speakers, used, pending = {}, {}, []
    drop = {"align_failed": 0, "speaker_cap": 0, "error": 0}
    n_ok, start = 0, time.time()
    for u, it in enumerate(items):
        if time.time() - start > LIMIT_S.get(lang, DEFAULT_LIMIT_S):
            break
        spk = speakers.setdefault(it["speaker"], len(speakers)) if it["speaker"] else -1
        if spk >= 0 and used.get(spk, 0) >= SPEAKER_CAP:
            drop["speaker_cap"] += 1
            continue
        try:
            toks = tokenise(it["text"])
            if not toks:
                continue
            for t in toks:
                t["digit"] = bool(DIGIT.search(t["w"]))
                said = verbalise(t["w"], lang) if t["digit"] else t["w"]
                said_rom = [romanise(p, lcode) for p in (said or "").split()]
                t["rom"] = "".join(said_rom)
                t["syl"] = sum(syllables(r, lcode) for r in said_rom if r) if t["rom"] else 0
            x = load(it)
            al = align(x, [t["rom"] or "*" for t in toks])
            if al is None:
                drop["align_failed"] += 1
                continue
            for t, a in zip(toks, al, strict=False):
                t.update({k: round(a[k], 3) for k in ("start", "end", "last_start", "first_end", "score")})
            used[spk] = used.get(spk, 0) + 1
            n_ok += 1
            row = {"lang": lang, "u": u, "spk": spk, "sec": round(len(x) / SR, 3), "tokens": toks,
                   "db": [int(v) for v in np.round(frame_db(x))]}
            pending.append((row, x))
            if len(pending) == 64:
                flush(pending)
        except Exception as e:  # noqa: BLE001
            drop["error"] += 1
            if drop["error"] <= 5:
                print("ERR", lang, it["id"], repr(e), flush=True)
    flush(pending)
    info[lang] = {
        "corpus": "FLEURS " + cfg + " train+dev" if cfg
                  else "Common Voice English, accent 'India and South Asia'",
        "utterances_available": len(items), "aligned": n_ok, "speakers": len(speakers), "dropped": drop,
    }
    nums, amb = set(), set(spoken["cardinal"](1, lang).lower().split())
    for n in list(range(100)) + [100, 1000, 100000, 10000000, 1000000]:
        nums.update(spoken["cardinal"](n, lang).replace("-", " ").lower().split())
    info[lang]["number_words"] = sorted(nums - amb - {"and"})
    info[lang]["ambiguous_number_words"] = sorted(amb)
    json.dump(info, open(f"{OUT}/info.json", "w"), ensure_ascii=False)
    print(lang, "aligned", n_ok, drop, "elapsed", round(time.time() - T0), flush=True)

dump.close()
with open(f"{OUT}/judge_proof/manifest.jsonl", "w", encoding="utf-8") as fh:
    fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in proof)
print("DONE total", round(time.time() - T0), "s", flush=True)
