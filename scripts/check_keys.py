"""Check each key in .env with one cheap call. Prints status only, never a key.

    uv run python scripts/check_keys.py            # check everything that is filled in
    uv run python scripts/check_keys.py --watch    # re-check every 20 s until Ctrl-C

Every call is free except Sarvam, whose check synthesises six characters (about ₹0.02). With --watch that
check runs once, then again only when the key in .env changes.
"""

from __future__ import annotations

import base64
import json
import re
import sys
import time
from pathlib import Path

import httpx

ENV = Path(__file__).resolve().parents[1] / ".env"
TIMEOUT = httpx.Timeout(30.0)
SECRETS: set[str] = set()  # every key read so far, so one replaced in .env during --watch stays hidden


def read_env() -> dict[str, str]:
    out: dict[str, str] = {}
    if not ENV.exists():
        return out
    for line in ENV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    SECRETS.update(v for k, v in out.items() if v and re.search("KEY|TOKEN|SECRET|PASSWORD", k.upper()))
    if out.get("KAGGLE_KEY"):  # as it is sent in the login header
        pair = f"{out.get('KAGGLE_USERNAME', '')}:{out['KAGGLE_KEY']}"
        SECRETS.add(base64.b64encode(pair.encode()).decode())
    return out


def mask(text: str) -> str:
    """Hide every key and token from .env, whichever vendor's it is, also as JSON or repr would show it."""
    forms = {f for s in SECRETS for f in (s, json.dumps(s)[1:-1], repr(s)[1:-1], repr(s.encode())[2:-1])}
    forms |= {f.replace("/", "\\/") for f in forms}
    for form in sorted(forms, key=len, reverse=True):
        text = text.replace(form, "<key>")
    return text


def _short(r: httpx.Response) -> str:
    body = mask(r.text)[:160].replace("\n", " ")  # masked first: a key cut in half would not be found
    return f"HTTP {r.status_code}: {body}"


def sarvam(key: str) -> str:
    r = httpx.post(
        "https://api.sarvam.ai/text-to-speech",
        headers={"api-subscription-key": key},
        json={"text": "नमस्ते", "language_code": "hi-IN", "model": "bulbul:v3"},
        timeout=TIMEOUT,
    )
    if r.status_code != 200:
        return "FAIL " + _short(r)
    n = len(base64.b64decode(r.json()["audios"][0]))
    return f"OK   bulbul:v3 returned {n} bytes of audio"


def elevenlabs(key: str) -> str:
    h = {"xi-api-key": key}
    r = httpx.get("https://api.elevenlabs.io/v1/user/subscription", headers=h, timeout=TIMEOUT)
    if r.status_code == 200:
        s = r.json()
        return (
            f"OK   tier={s.get('tier')} used={s.get('character_count')}"
            f"/{s.get('character_limit')} characters"
        )
    r2 = httpx.get("https://api.elevenlabs.io/v1/models", headers=h, timeout=TIMEOUT)
    if r2.status_code == 200:
        ids = [m.get("model_id") for m in r2.json()]
        return f"OK   key works but cannot read the quota ({r.status_code}); models: {', '.join(ids[:8])}"
    return "FAIL " + _short(r2)


def groq(key: str) -> str:
    r = httpx.get(
        "https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=TIMEOUT
    )
    if r.status_code != 200:
        return "FAIL " + _short(r)
    ids = sorted(m["id"] for m in r.json().get("data", []))
    whisper = [i for i in ids if "whisper" in i]
    return f"OK   {len(ids)} models; speech-to-text: {', '.join(whisper) or 'none listed'}"


def gemini(key: str) -> str:
    r = httpx.get(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
        headers={"x-goog-api-key": key},
        timeout=TIMEOUT,
    )
    if r.status_code != 200:
        return "FAIL " + _short(r)
    names = [m["name"].removeprefix("models/") for m in r.json().get("models", [])]
    stt = [n for n in names if "transcribe" in n]
    return f"OK   {len(names)} models; speech-to-text: {', '.join(stt) or 'none listed'}"


def huggingface(key: str) -> str:
    r = httpx.get(
        "https://huggingface.co/api/whoami-v2", headers={"Authorization": f"Bearer {key}"}, timeout=TIMEOUT
    )
    if r.status_code != 200:
        return "FAIL " + _short(r)
    role = r.json().get("auth", {}).get("accessToken", {}).get("role", "?")
    return f"OK   token role={role}"


def openrouter(key: str) -> str:
    r = httpx.get(
        "https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"}, timeout=TIMEOUT
    )
    if r.status_code != 200:
        return "FAIL " + _short(r)
    d = r.json().get("data", {})
    return f"OK   usage=${d.get('usage')} limit={d.get('limit')} free_tier={d.get('is_free_tier')}"


def kaggle(env: dict[str, str]) -> str:
    url = "https://www.kaggle.com/api/v1/kernels/list?page=1&pageSize=1"
    token = env.get("KAGGLE_API_TOKEN")
    if token:
        r = httpx.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT)
    elif env.get("KAGGLE_USERNAME") and env.get("KAGGLE_KEY"):
        r = httpx.get(url, auth=(env["KAGGLE_USERNAME"], env["KAGGLE_KEY"]), timeout=TIMEOUT)
    else:
        return "--   empty"
    return "OK   API reachable with this token" if r.status_code == 200 else "FAIL " + _short(r)


CHECKS = [
    ("Sarvam", "SARVAM_API_KEY", sarvam),
    ("ElevenLabs", "ELEVENLABS_API_KEY", elevenlabs),
    ("Groq", "GROQ_API_KEY", groq),
    ("Gemini", "GEMINI_API_KEY", gemini),
    ("Hugging Face", "HF_TOKEN", huggingface),
    ("OpenRouter", "OPENROUTER_API_KEY", openrouter),
]


PAID = {"Sarvam"}


def run_once(paid_seen: dict[str, tuple[str, str]] | None = None) -> dict[str, str]:
    """Status per service. --watch passes `paid_seen`: the last key and status of each paid check."""
    env = read_env()
    results: dict[str, str] = {}
    for label, var, fn in CHECKS:
        key = env.get(var, "")
        if not key:
            results[label] = "--   empty"
            continue
        seen = (paid_seen or {}).get(label)
        if seen and seen[0] == key:
            results[label] = f"{seen[1]} (not re-run: paid check, same key)"
            continue
        try:
            results[label] = mask(fn(key))
        except Exception as exc:  # noqa: BLE001 - report any failure without the key
            results[label] = f"FAIL {type(exc).__name__}: {mask(str(exc))[:160]}"
        if paid_seen is not None and label in PAID:
            paid_seen[label] = (key, results[label])
    try:
        results["Kaggle"] = mask(kaggle(env))
    except Exception as exc:  # noqa: BLE001
        results["Kaggle"] = f"FAIL {type(exc).__name__}"
    return results


def main() -> None:
    watch = "--watch" in sys.argv
    paid_seen: dict[str, tuple[str, str]] | None = {} if watch else None
    if watch:
        print("Sarvam's check is paid (about ₹0.02): it runs once, then only when its key changes")
    while True:
        res = run_once(paid_seen)
        print(time.strftime("%H:%M:%S"))
        for label, status in res.items():
            print(f"  {label:<13} {status}")
        if not watch:
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
