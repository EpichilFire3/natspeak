"""Pilot: are critical values lost on a noisy phone line, and do pace or text reshaping help?

uv run python scripts/pilot_headroom.py show|synth|first|all|verbatim
Every vendor answer is cached under out/pilot/cache, so reruns are free.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import sys
import time
import zlib
from math import gcd
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from voice_ai.channel import sim
from voice_ai.config import get_settings
from voice_ai.text import spoken

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/pilot"
CACHE, AUDIO = OUT / "cache", OUT / "audio"
KINDS = {"amount", "date", "time", "phone", "code"}
LANGS = ["hi", "mr", "gu", "en"]
IDS = {
    "hi": "01 07 03 13 09 15 18 20 24 12",
    "mr": "01 07 03 08 16 04 11 18 23 25",
    "gu": "01 06 03 13 16 11 07 12 28 21",
    "en": "01 08 14 18 20 03 17 23 25 15",
}
CONDS = ["default", "slow", "shaped"]
CHANNELS = ["wideband", "phone", "snr10", "snr5", "snr0"]
EL_VOICE, SV_VOICE = "21m00Tcm4TlvDq8ikWAM", "shubh"
SARVAM_CAP_INR, SARVAM_INR_PER_CHAR = 41.0, 3 / 1000   # leaves ₹4 of ₹45 for verbatim STT
EL_CAP = 6500


def utterances():
    out = {}
    for lang, ids in IDS.items():
        rows = {r["id"]: r for r in map(json.loads, open(ROOT / f"data/bench/{lang}.jsonl"))}
        frozen = OUT / f"utterances_{lang}.json"  # the bench files are still being edited by others
        if not frozen.exists():
            chosen = [rows[f"{lang}-b{i}"] for i in ids.split()]
            frozen.write_text(json.dumps(chosen, ensure_ascii=False, indent=1))
        out[lang] = json.loads(frozen.read_text())
    return out


def groups_for(value: str, kind: str):
    n = len(value)
    if kind == "phone":
        if value.startswith("1800"):
            return [4, 3, 3]
        if value.startswith("0"):
            return [3, 4, 4]
        return [5, 5]
    if n <= 3:
        return None
    if n == 4:
        return [2, 2]
    return [3, 3, 3, 3, 3]


def reshape(u):
    text = u["text"]
    for s in reversed([s for s in u["spans"] if s["kind"] in KINDS]):
        kind, val = s["kind"], s["value"]
        if kind in ("phone", "code"):
            said = spoken.digits(val, u["language"], groups_for(val, kind))
        else:
            said = spoken.say(kind, val, u["language"])
        before, after = text[: s["char_start"]], text[s["char_end"] :]
        # do not say a word twice when the sentence already carries it outside the span
        w, rest = said.split(), after.split()
        if rest and w and w[-1] == rest[0].strip(".,;?"):
            w = w[:-1]
        if w and before.split() and w[0] == before.split()[-1]:
            w = w[1:]
        text = before + " ".join(w) + after
    return text


def key_of(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]


def spent():
    led = [json.loads(p.read_text()) for p in CACHE.glob("tts_*.json")]
    return (sum(r["chars"] for r in led if r["vendor"] == "sarvam"),
            sum(r["chars"] for r in led if r["vendor"] == "elevenlabs"))


def request_for(vendor, u, cond):
    text = reshape(u) if cond == "shaped" else u["text"]
    if vendor == "sarvam":
        body = {"text": text, "language_code": u["language"], "model": "bulbul:v3", "speaker": SV_VOICE,
                "speech_sample_rate": 24000, "output_audio_codec": "wav"}
        if cond == "slow":
            body["pace"] = 0.8
        url = "https://api.sarvam.ai/text-to-speech"
    else:
        body = {"text": text, "language_code": u["language"].split("-")[0], "model_id": "eleven_v3"}
        if cond == "slow":
            body["voice_settings"] = {"speed": 0.8}
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{EL_VOICE}/with-timestamps?output_format=wav_24000"
    return url, body, text


def synth(vendor, u, cond, http):
    url, body, text = request_for(vendor, u, cond)
    k = key_of([url, body])
    meta, wav = CACHE / f"tts_{k}.json", CACHE / f"tts_{k}.wav"
    if meta.exists() and wav.exists():
        return wav, text
    sv, el = spent()
    if vendor == "sarvam" and (sv + len(text)) * SARVAM_INR_PER_CHAR > SARVAM_CAP_INR:
        return None, text
    if vendor == "elevenlabs" and el + len(text) > EL_CAP:
        return None, text
    s = get_settings()
    head = ({"api-subscription-key": s.sarvam_api_key.get_secret_value().strip()} if vendor == "sarvam"
            else {"xi-api-key": s.elevenlabs_api_key.get_secret_value().strip()})
    for attempt in range(5):
        r = http.post(url, json=body, headers=head)
        if r.status_code != 429 and r.status_code < 500:
            break
        time.sleep(5 * 2**attempt)
    if r.status_code != 200:
        raise SystemExit(f"{vendor} {r.status_code}: {r.text[:300]}")
    j = r.json()
    data = base64.b64decode("".join(j["audios"]) if vendor == "sarvam" else j["audio_base64"])
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    sf.write(wav, x.mean(axis=1), sr, subtype="PCM_16")
    meta.write_text(json.dumps({"vendor": vendor, "chars": len(text), "body": body}, ensure_ascii=False))
    return wav, text


def load16or8(x, sr, rate):
    d = gcd(sr, rate)
    return resample_poly(x, rate // d, sr // d) if sr != rate else x


def active_rms(x, sr):
    n = int(0.02 * sr)
    f = x[: len(x) // n * n].reshape(-1, n)
    p = (f**2).mean(axis=1)
    return float(np.sqrt(p[p > p.max() * 1e-3].mean()))  # frames within 30 dB of the loudest


_pool = None


def babble_pool(U, http):
    """Default Sarvam clips of the first three utterances per language, on the line's rate and band."""
    global _pool
    if _pool is None:
        _pool = []
        for lang in LANGS:
            for u in U[lang][:3]:
                wav, _ = synth("sarvam", u, "default", http)
                x, sr = sf.read(wav, dtype="float64")
                v = sim._band_limit(load16or8(x, sr, 8000), 8000, (300, 3400))
                _pool.append((u["id"], v / active_rms(v, 8000)))
    return _pool


def channel(x, sr, name, uid, U, http):
    x = np.asarray(x, dtype=np.float64)
    x = x * (10 ** (-23 / 20) / active_rms(x, sr))  # same speech level for every clip
    x = np.concatenate([np.zeros(sr // 5), x, np.zeros(sr // 5)])
    if name == "wideband":
        return load16or8(x, sr, 16000), 16000
    y = sim._band_limit(load16or8(x, sr, 8000), 8000, (300, 3400))
    if name.startswith("snr"):
        # same noise for every condition and vendor
        rng = np.random.default_rng([zlib.crc32(uid.encode()), 7])
        others = [v for i, v in babble_pool(U, http) if i != uid]
        noise = np.zeros(len(y))
        for j in rng.permutation(len(others))[:8]:
            v = others[j]
            noise += 10 ** (rng.uniform(-6, 0) / 20) * v[(np.arange(len(y)) + rng.integers(len(v))) % len(v)]
        noise /= np.sqrt(np.mean(noise**2))
        y = y + noise * 10 ** (-23 / 20) * 10 ** (-int(name[3:]) / 20)
    y = np.clip(y, -1, 1)
    return sim.mulaw_decode(sim.mulaw_encode((y * 32767).astype(np.int16))) / 32768.0, 8000


_last = [0.0]


def groq_asr(x, sr, lang, http):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    data = buf.getvalue()
    k = hashlib.sha256(data + lang.encode()).hexdigest()[:24]
    path = CACHE / f"asr_{k}.json"
    if path.exists():
        return json.loads(path.read_text())["text"]
    key = get_settings().groq_api_key.get_secret_value().strip()
    for _ in range(40):
        time.sleep(max(0, _last[0] + 6.1 - time.time()))  # 10 requests a minute on this account
        _last[0] = time.time()
        try:
            r = http.post("https://api.groq.com/openai/v1/audio/transcriptions",
                          headers={"Authorization": f"Bearer {key}"},
                          files={"file": ("a.wav", data, "audio/wav")},
                          data={"model": "whisper-large-v3", "language": lang, "temperature": "0",
                                "response_format": "json"})
        except httpx.HTTPError as e:
            print("net", type(e).__name__, flush=True)
            time.sleep(10)
            continue
        if r.status_code == 200:
            text = r.json()["text"].strip()
            path.write_text(json.dumps({"text": text}, ensure_ascii=False))
            return text
        if r.status_code == 429 or r.status_code >= 500:
            wait = float(r.headers.get("retry-after", 20))
            print(f"groq {r.status_code}, waiting {wait:.0f}s", r.text[:200], flush=True)
            time.sleep(min(wait + 1, 300))
            continue
        raise SystemExit(f"groq {r.status_code}: {r.text[:300]}")
    raise SystemExit("groq: gave up")


def jobs(U, first_only):
    """(vendor, utterance, index) in running order: the first three per language first."""
    out = []
    for lo, hi in ((0, 3), (3, 10)):
        for vendor, n in (("sarvam", 10), ("elevenlabs", 5)):
            for i in range(lo, min(hi, n)):
                out += [(vendor, U[lang][i], i) for lang in LANGS]
        if first_only:
            break
    return out


# (conditions, channels), most decisive first: a stopped run still answers the questions in order
PHASES = [(["default"], ["wideband", "phone", "snr5"]), (["slow", "shaped"], ["snr5"]),
          (["slow", "shaped"], ["wideband"]), (["slow", "shaped"], ["phone"]),
          (["default"], ["snr10", "snr0"]),
          (["slow", "shaped"], ["snr0", "snr10"])]


def run():
    U = utterances()
    rows = []
    with httpx.Client(timeout=90) as http:
        babble_pool(U, http)
        for p, (conds, channels) in enumerate(PHASES):
            for n, (vendor, u, _) in enumerate(jobs(U, False)):
                lang = u["language"].split("-")[0]
                for cond in conds:
                    wav, sent = synth(vendor, u, cond, http)
                    if wav is None:
                        print("cap reached, skipped", vendor, u["id"], cond, flush=True)
                        continue
                    x, sr = sf.read(wav, dtype="float32")
                    dest = AUDIO / lang / u["id"]
                    dest.mkdir(parents=True, exist_ok=True)
                    sf.write(dest / f"{vendor}__{cond}__clean.wav", x, sr, subtype="PCM_16")
                    for ch in channels:
                        y, rate = channel(x, sr, ch, u["id"], U, http)
                        if ch in ("phone", "snr5"):
                            sf.write(dest / f"{vendor}__{cond}__{ch}.wav", y, rate, subtype="PCM_16")
                        heard = groq_asr(y, rate, lang, http)
                        for s in u["spans"]:
                            if s["kind"] in KINDS:
                                rows.append(dict(
                                    utterance=u["id"], language=lang, vendor=vendor, condition=cond,
                                    channel=ch, kind=s["kind"], expected=s["value"],
                                    written=u["text"][s["char_start"]:s["char_end"]], sent=sent,
                                    transcript=heard, clip_seconds=round(len(x) / sr, 3)))
                write(rows)
                print("phase", p, n, vendor, u["id"], flush=True)


def write(rows):
    if rows:
        with open(OUT / "results_raw.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


def verbatim():
    """Second opinion on default and shaped wideband clips: Sarvam STT in verbatim mode shows the reading."""
    U = utterances()
    key = get_settings().sarvam_api_key.get_secret_value().strip()
    out, seconds = [], 0.0
    with httpx.Client(timeout=90) as http:
        for vendor, u, _ in jobs(U, False):
            for cond in (["default", "shaped"] if vendor == "elevenlabs" else ["default"]):
                wav, _ = synth(vendor, u, cond, http)
                if wav is None:
                    continue
                k = hashlib.sha256(wav.read_bytes() + b"verbatim").hexdigest()[:24]
                path = CACHE / f"stt_{k}.json"
                info = sf.info(wav)
                seconds += info.duration
                if not path.exists():
                    x, sr = sf.read(wav, dtype="float32")
                    buf = io.BytesIO()
                    sf.write(buf, load16or8(x, sr, 16000), 16000, format="WAV", subtype="PCM_16")
                    r = http.post("https://api.sarvam.ai/speech-to-text",
                                  headers={"api-subscription-key": key},
                                  files={"file": ("a.wav", buf.getvalue(), "audio/wav")},
                                  data={"model": "saaras:v4", "mode": "verbatim",
                                        "language_code": u["language"]})
                    if r.status_code != 200:
                        print("stt", r.status_code, r.text[:200])
                        time.sleep(5)
                        continue
                    path.write_text(json.dumps({"text": r.json()["transcript"]}, ensure_ascii=False))
                    time.sleep(0.5)
                out.append(dict(vendor=vendor, utterance=u["id"], condition=cond, sent=u["text"],
                                heard=json.loads(path.read_text())["text"]))
    (OUT / "verbatim.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(len(out), "clips,", round(seconds), "s, about Rs", round(seconds / 60 * 0.49, 2))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "show":
        U = utterances()
        total = {"sarvam": 0, "elevenlabs": 0}
        for lang in LANGS:
            for i, u in enumerate(U[lang]):
                print(u["id"], reshape(u))
                c = 2 * len(u["text"]) + len(reshape(u))
                total["sarvam"] += c
                if i < 5:
                    total["elevenlabs"] += c
        print(total)
    elif mode == "synth":
        U = utterances()
        with httpx.Client(timeout=90) as http:
            for vendor, u, _ in jobs(U, False):
                for cond in CONDS:
                    if synth(vendor, u, cond, http)[0] is None:
                        print("cap", vendor, u["id"], cond)
        print(spent())
    elif mode == "verbatim":
        verbatim()
    else:
        run()
