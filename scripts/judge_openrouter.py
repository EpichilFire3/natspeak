#!/usr/bin/env python3
"""Transcribe clips with a Gemini model through OpenRouter: the paid third judge. See docs/judges.md.

    uv run python scripts/judge_openrouter.py --audio-dir DIR --manifest DIR/manifest.jsonl --out FILE

Manifest and output are the Kaggle judge's (docs/kaggle.md): ``{"id", "path", "language"}`` in, and
``{"id", "model", "text"}`` out. A ``text`` field in the manifest is the reference: it is never sent, and
makes the command print word error rate.

A clip without a usable transcript is **not** in --out, so it stays unscored instead of counting as "not
heard". It is in ``<out>.failed.jsonl`` with a status: ``http_<code>``, ``network``, ``empty``, ``refused``,
``truncated``, ``wrong_script``, ``bad_audio``, ``bad_response`` or ``not_sent`` (the cap was reached). A clip
the model says it cannot make out is a real "not heard": its text is ``[unclear]`` or ``[no speech]``.

Every answer is cached under cache/openrouter_judge/, so a rerun costs nothing and picks up
where the last one stopped. --max-usd limits one run.
Exit code: 0 all clips transcribed, 1 some failed, 3 stopped at the cap.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_run import edit_distance, words  # noqa: E402  (the same word error rate as the Kaggle judge)

ROOT = Path(__file__).resolve().parents[1]
API = "https://openrouter.ai/api/v1"
MODEL = "google/gemini-3.5-flash-lite"
LANGUAGES = {
    "hi-IN": ("Hindi", "Devanagari"),
    "mr-IN": ("Marathi", "Devanagari"),
    "gu-IN": ("Gujarati", "Gujarati"),
    "en-IN": ("Indian English", "Latin"),
}
PROMPT = """Transcribe this audio clip. The speech is in {language}.
Write exactly what is said, word for word, in {script} script, including any words \
borrowed from another language.
- Do not translate, summarise, correct or complete anything. If a word is said wrongly, oddly or twice, \
write it that way.
- Write every number in words, the way it is spoken. Do not turn it into digits, regroup it or reformat it. \
A number said digit by digit is written digit by digit.
- Letters of the English alphabet that are said by name are written as capitals: A B C, AM, PM.
- If a part cannot be made out, write [unclear] for that part. Do not guess.
- Write only the transcript: no commentary, labels, timestamps or quotation marks.
- If the clip has no intelligible speech at all, write only [no speech]."""
SETTINGS: dict[str, Any] = {"temperature": 0, "seed": 0}
EFFORTS = ["none", "minimal", "low", "medium", "high"]  # cheapest first
ATTEMPTS = 6
BLOCKED = {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}
# Used only to reserve money before a call; the bill is what the API reports. Set to err upwards.
AUDIO_TOKENS_PER_S, PROMPT_TOKENS = 35, 400
REFUSAL = re.compile(r"^\W*(i'?m sorry|i am sorry|sorry|i can(no|')t|i am unable|i'm unable|as an ai|unable)"
                     r"\b.*\b(audio|transcri\w*)\b", re.I | re.S)


class Failed(Exception):
    """This clip has no transcript. `status` says why."""

    def __init__(self, status: str, detail: str = "") -> None:
        super().__init__(status)
        self.status, self.detail = status, detail[:300]


class Budget:
    """Money is reserved before a call and settled after it, so parallel calls cannot pass the cap."""

    def __init__(self, cap: float) -> None:
        self.cap, self.spent, self.reserved, self.stopped = cap, 0.0, 0.0, False
        self._cond = threading.Condition()

    def reserve(self, usd: float) -> bool:
        with self._cond:
            while not self.stopped and self.spent + self.reserved + usd > self.cap:
                if self.reserved <= 1e-12:  # nothing in flight that could still come in under its reserve
                    self.stopped = True
                    break
                self._cond.wait()
            if self.stopped:
                self._cond.notify_all()
                return False
            self.reserved += usd
            return True

    def settle(self, reserved: float, spent: float) -> None:
        with self._cond:
            self.reserved -= reserved
            self.spent += spent
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self.stopped = True
            self._cond.notify_all()


def read_key(env_file: Path) -> str:
    value = os.environ.get("OPENROUTER_API_KEY", "")
    if not value and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, rest = line.strip().partition("=")
            if name.strip() == "OPENROUTER_API_KEY":
                value = rest.strip().strip("\"'")
    if not value:
        sys.exit("OPENROUTER_API_KEY is not set in the environment or .env")
    return value


def prompt_for(language: str) -> str:
    name, script = LANGUAGES[language]
    return PROMPT.format(language=name, script=script)


def cache_key(audio: bytes, model: str, prompt: str) -> str:
    parts = [hashlib.sha256(audio).hexdigest(), model, prompt, json.dumps(SETTINGS, sort_keys=True)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def as_pcm16(audio: bytes) -> tuple[bytes, float]:
    """The clip as 16-bit WAV (same rate and channels) and its length in seconds."""
    try:
        with sf.SoundFile(io.BytesIO(audio)) as f:
            seconds = f.frames / f.samplerate
            if f.format == "WAV" and f.subtype == "PCM_16":
                return audio, seconds
            data, rate = f.read(dtype="float32"), f.samplerate
    except (sf.LibsndfileError, ZeroDivisionError) as e:
        raise Failed("bad_audio", type(e).__name__) from None
    buf = io.BytesIO()
    sf.write(buf, data, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue(), seconds


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class Judge:
    def __init__(self, key: str, model: str, budget: Budget, cache_dir: Path,
                 transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._key, self.model, self.budget, self.cache_dir, self.sleep = key, model, budget, cache_dir, sleep
        # The key goes on the completion requests alone. No HTTP-Referer or X-Title: they name the caller.
        self.http = httpx.Client(transport=transport, timeout=httpx.Timeout(120, connect=20))
        self.effort: str | None = None
        self.prices: dict[str, float] = {}

    def look_up_model(self) -> None:
        """Price, audio support and lowest reasoning effort, from OpenRouter's public model list."""
        r = self.http.get(f"{API}/models")
        if r.status_code != 200:
            sys.exit(f"cannot read OpenRouter's model list: HTTP {r.status_code}")
        found = next((m for m in r.json()["data"] if m["id"] == self.model), None)
        if found is None:
            sys.exit(f"{self.model} is not in OpenRouter's model list")
        if "audio" not in found["architecture"]["input_modalities"]:
            sys.exit(f"{self.model} does not take audio input")
        p = found["pricing"]
        self.prices = {"text": float(p["prompt"]), "audio": float(p.get("audio") or p["prompt"]),
                       "out": float(p["completion"])}
        if min(self.prices.values()) < 0:
            sys.exit(f"{self.model} has no fixed price, so the cap could not be kept")
        efforts = (found.get("reasoning") or {}).get("supported_efforts") or []
        self.effort = next((e for e in EFFORTS if e in efforts), None)

    def body(self, wav: bytes, prompt: str, max_tokens: int) -> dict[str, Any]:
        data = base64.b64encode(wav).decode()
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
            ]}],
            **SETTINGS,
            "max_tokens": max_tokens,
            "provider": {"require_parameters": True},  # only hosts that honour temperature and seed
        }
        if self.effort:
            body["reasoning"] = {"effort": self.effort}
        return body

    def cached(self, key: str) -> dict[str, Any] | None:
        try:
            return json.loads((self.cache_dir / f"{key}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def transcribe(self, audio: bytes, language: str) -> str:
        """The transcript, or `Failed`. The caller has already looked in the cache."""
        prompt = prompt_for(language)
        wav, seconds = as_pcm16(audio)
        max_tokens = 512 + int(60 * seconds)
        estimate = (seconds * AUDIO_TOKENS_PER_S * self.prices["audio"] + PROMPT_TOKENS * self.prices["text"]
                    + max_tokens * self.prices["out"])
        answer, cost = self._post(self.body(wav, prompt, max_tokens), estimate)
        entry: dict[str, Any] = {
            "model": self.model, "served_by": answer.get("model"), "provider": answer.get("provider"),
            "language": language, "audio_sha256": hashlib.sha256(audio).hexdigest(),
            "seconds": round(seconds, 3),
            "effort": self.effort, "usage": answer.get("usage"), "cost_usd": cost, "time": time.time(),
        }
        choice = answer["choices"][0]
        message = choice.get("message") or {}
        entry["answer"] = {
            "content": self.clean(message.get("content")), "refusal": self.clean(message.get("refusal")),
            "finish_reason": choice.get("finish_reason"),
            "native_finish_reason": choice.get("native_finish_reason"),
        }
        write_atomic(self.cache_dir / f"{cache_key(audio, self.model, prompt)}.json",
                     json.dumps(entry, ensure_ascii=False, indent=1))
        return read_answer(entry)

    def _post(self, body: dict[str, Any], estimate: float) -> tuple[dict[str, Any], float]:
        last, wait = Failed("network"), 0.0
        for attempt in range(ATTEMPTS):
            if attempt:
                self.sleep(wait)
            wait = min(60.0, 2.0 ** (attempt + 1))
            if not self.budget.reserve(estimate):
                raise Failed("not_sent", "the spending cap was reached")
            spent = estimate  # until the bill is known: a call that broke off may have been charged
            try:
                r = self.http.post(f"{API}/chat/completions", json=body,
                                   headers={"Authorization": f"Bearer {self._key}"})
                try:
                    data = r.json()
                except ValueError:
                    data = {}
                data = data if isinstance(data, dict) else {}
                billed = (data.get("usage") or {}).get("cost")
                if billed is not None:
                    spent = float(billed)
                elif r.status_code != 200:
                    spent = 0.0
            except httpx.HTTPError as e:
                last = Failed("network", type(e).__name__)
                continue
            finally:
                self.budget.settle(estimate, spent)
            choice = (data.get("choices") or [{}])[0]
            error = data.get("error") or choice.get("error")
            native = choice.get("native_finish_reason")
            if choice.get("finish_reason") == "error" and not blocked(native) and not error:
                # The text so far looks like a whole transcript, so it must not be used.
                error = {"code": 502, "message": "the answer broke off"}
            if r.status_code == 200 and not error:
                if not data.get("choices"):
                    raise Failed("bad_response", "no choices in the answer")
                return data, spent
            error = error if isinstance(error, dict) else {}
            code = r.status_code if r.status_code != 200 else error.get("code") or 502
            last = Failed(f"http_{code}", self.clean(error.get("message")))
            if not (code == 429 or (isinstance(code, int) and code >= 500)):
                raise last
            try:
                wait = max(wait, min(120.0, float(r.headers.get("retry-after", 0))))
            except ValueError:
                pass
        raise last

    def clean(self, text: Any) -> str:
        return str(text or "").replace(self._key, "<key>")


def blocked(native_finish_reason: Any) -> bool:
    """Google's filters can also stop an answer half way: the text so far then looks like a transcript."""
    return str(native_finish_reason).upper() in BLOCKED


def read_answer(entry: dict[str, Any]) -> str:
    """The transcript in a cache entry, or `Failed`. Judged on reading, so a new rule needs no new call."""
    answer = entry["answer"]
    text, refusal = answer["content"].strip(), answer["refusal"]
    reason, native = answer["finish_reason"], answer["native_finish_reason"]
    if refusal or reason == "content_filter" or blocked(native) or REFUSAL.search(text):
        raise Failed("refused", refusal or text or f"finish reason {native}")
    if reason == "length":
        raise Failed("truncated", text)  # nearly always a loop
    if not text:
        raise Failed("empty", f"finish reason {native}")
    if entry["language"] != "en-IN" and text.isascii() and len(re.findall(r"\b[a-z]{2,}\b", text)) >= 4:
        raise Failed("wrong_script", text)  # romanised: heard, but the matcher cannot read it
    return text


def read_manifest(path: Path, audio_dir: Path) -> list[dict[str, Any]]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        sys.exit("manifest is empty or has duplicate ids")
    for r in rows:
        if r["language"] not in LANGUAGES:
            sys.exit(f"{r['id']}: unknown language {r['language']!r}")
        r["path"] = audio_dir / r["path"]  # an absolute path stays as it is
        if not r["path"].is_file():
            sys.exit(f"{r['id']}: no such file {r['path']}")
    return rows


def check_out(out: Path, model: str) -> None:
    if out.exists():
        lines = out.read_text(encoding="utf-8").splitlines()
        others = {str(json.loads(x).get("model")) for x in lines if x.strip()} - {model}
        if others:
            sys.exit(f"{out} holds transcripts of {', '.join(sorted(others))}; give another --out")


def run(rows: list[dict[str, Any]], out: Path, judge: Judge, concurrency: int) -> int:
    """Transcribe, write the two files, print a summary, return the exit code."""
    groups: dict[str, list[dict[str, Any]]] = {}  # equal audio in the same language is sent once
    for r in rows:
        key = cache_key(r["path"].read_bytes(), judge.model, prompt_for(r["language"]))
        groups.setdefault(key, []).append(r)
    got: dict[str, str | Failed] = {}
    todo = []
    for key, same in groups.items():
        entry = judge.cached(key)
        if entry is None:
            todo.append((key, same[0]))
            continue
        try:
            got[key] = read_answer(entry)
        except Failed as e:
            got[key] = e
    print(f"{len(rows)} clips: {len(got)} answers cached, {len(todo)} to ask for", flush=True)

    def work(item: tuple[str, dict[str, Any]]) -> None:
        key, r = item
        try:
            got[key] = judge.transcribe(r["path"].read_bytes(), r["language"])
        except Failed as e:
            got[key] = e
            if e.status != "not_sent":
                print(f"{r['id']}: {e.status} {e.detail[:120]}", flush=True)

    if todo:
        judge.look_up_model()
        with ThreadPoolExecutor(concurrency) as pool:
            jobs = [pool.submit(work, item) for item in todo]
            try:
                for j in jobs:
                    j.result()
            except BaseException:  # Ctrl-C: let the calls in flight finish, send no more
                judge.budget.stop()
                write_outputs(rows, groups, got, out, judge.model)
                raise
    texts, failed = write_outputs(rows, groups, got, out, judge.model)
    print(f"{len(texts)} transcripts in {out}; {len(failed)} without one"
          + (f", see {failed_path(out)}" if failed else ""))
    print(f"not made out at all ([unclear] or [no speech]): {sum(map(blank, texts.values()))}")
    print(f"spent in this run: US${judge.budget.spent:.5f} of US${judge.budget.cap:.2f}")
    print_wer(rows, texts, judge.model)
    if any(f["status"] == "not_sent" for f in failed):
        print("stopped at the cap; run the same command again to go on")
        return 3
    return 1 if failed else 0


def blank(text: str) -> bool:
    return not re.sub(r"\[(unclear|no speech)\]|\W", "", text)


def failed_path(out: Path) -> Path:
    return out.with_name(out.name + ".failed.jsonl")


def write_outputs(rows, groups, got, out: Path, model: str) -> tuple[dict[str, str], list[dict[str, Any]]]:
    key_of = {r["id"]: key for key, same in groups.items() for r in same}
    texts: dict[str, str] = {}
    failed: list[dict[str, Any]] = []
    for r in rows:
        answer = got.get(key_of[r["id"]], Failed("not_sent", "the run was interrupted"))
        if isinstance(answer, Failed):
            failed.append({"id": r["id"], "model": model, "status": answer.status, "detail": answer.detail})
        else:
            texts[r["id"]] = answer
    lines = [{"id": i, "model": model, "text": t} for i, t in texts.items()]
    for path, data in ((out, lines), (failed_path(out), failed)):
        write_atomic(path, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data))
    if not failed:
        failed_path(out).unlink()
    return texts, failed


def print_wer(rows: list[dict[str, Any]], texts: dict[str, str], model: str) -> None:
    score: dict[str, list[int]] = {}
    for r in rows:
        if r.get("text") and r["id"] in texts:
            want = words(r["text"])
            for name in (r["language"], "all"):
                s = score.setdefault(name, [0, 0, 0])
                s[0] += edit_distance(want, words(texts[r["id"]]))
                s[1] += len(want)
                s[2] += 1
    for name, (e, n, clips) in sorted(score.items()):
        print(f"WER {model} {name}: {100 * e / max(n, 1):.1f}% ({e}/{n} words, {clips} clips)")


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None,
         sleep: Callable[[float], None] = time.sleep) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-usd", type=float, default=0.60, help="cap for this run")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "cache" / "openrouter_judge")
    ap.add_argument("--env-file", type=Path, default=ROOT / ".env")
    a = ap.parse_args(argv)
    rows = read_manifest(a.manifest, a.audio_dir)
    check_out(a.out, a.model)
    judge = Judge(read_key(a.env_file), a.model, Budget(a.max_usd), a.cache_dir, transport, sleep)
    with judge.http:
        return run(rows, a.out, judge, max(1, a.concurrency))


if __name__ == "__main__":
    sys.exit(main())
