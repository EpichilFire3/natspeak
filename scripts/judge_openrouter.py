#!/usr/bin/env python3
"""Transcribe clips with a Gemini model through OpenRouter: the paid third judge. See docs/judges.md.

    uv run python scripts/judge_openrouter.py --audio-dir DIR --manifest DIR/manifest.jsonl --out FILE

Manifest and output are the Kaggle judge's (docs/kaggle.md): ``{"id", "path", "language"}`` in, and
``{"id", "model", "text"}`` out. A ``text`` field in the manifest is the reference: it is never sent, and
makes the command print word error rate.

A clip without a usable transcript is **not** in --out, so it stays unscored instead of counting as "not
heard". It is in ``<out>.failed.jsonl`` with a status: ``http_<code>``, ``network``, ``empty``, ``refused``,
``truncated``, ``bad_audio``, ``bad_response`` or ``not_sent`` (the run stopped first). A clip
the model says it cannot make out is a real "not heard": its text is ``[unclear]`` or ``[no speech]``.

A Hindi, Marathi or Gujarati clip that comes back in the wrong script is asked for once more, more strictly.
If that does not help, its line in --out keeps the first text and also has ``"wrong_script": true``.

Every answer is cached under cache/openrouter_judge/, unreadable ones too, so a rerun costs nothing and picks
up where the last one stopped. --retry-failed asks (and pays) again where the cached answer was no transcript.

Every call is written to a ledger beside the cache folder (cache/openrouter_judge.ledger.jsonl). --max-usd
limits the ledger's total, so all runs on one cache folder share one cap. --ledger-total prints that total.
A 401, 402 or 403, or several 429 in a row, stops the run.
Exit code: 0 all clips transcribed, 1 some failed, 3 stopped at the cap, 4 stopped by the account, the rate
limit or a ledger that cannot be written.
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
import unicodedata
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
STRICT_PROMPT = """Transcribe this audio clip. The speech is in {language}.
Write every word in {script} script, never in Latin letters. Do not translate: write the same words that are \
said, with numbers in words. Only letters of the English alphabet that are said by name are written as \
capitals: A B C.
If a part cannot be made out, write [unclear]. If there is no intelligible speech at all, write only \
[no speech]."""
SCRIPTS = {"Devanagari": ("\u0900", "\u097f"), "Gujarati": ("\u0a80", "\u0aff")}
SETTINGS: dict[str, Any] = {"temperature": 0, "seed": 0}
EFFORTS = ["none", "minimal", "low", "medium", "high"]  # cheapest first
ATTEMPTS = 6
UNANSWERED_SENDS = 2  # a request with no answer, or one that broke off, may be billed: sent again only once
RATE_LIMIT_STOP = 5  # 429 answers in a row, over the whole run
ACCOUNT_ERRORS = {401, 402, 403}
TIMEOUT_CODES = {408, 504, 524}  # a gateway gave up waiting: the model may have run, and billed
NEVER_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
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
        self.broke_off = False  # the model had begun to answer
        self.upstream = False  # a 200 that holds only a server error, which may be billed


class Unreadable(Failed):
    """A 200 answer that holds no transcript we can find. It was paid for, so the raw text is kept."""

    def __init__(self, detail: str, raw: str, cost: float) -> None:
        super().__init__("bad_response", detail)
        self.raw, self.cost = raw, cost


class NeedsCall(Exception):
    """The cache alone cannot settle this clip."""


class WrongScript(str):
    """A transcript that stayed in the wrong script after the second request."""


class Ledger:
    """One JSON line per call, beside the cache folder. It only grows."""

    def __init__(self, cache_dir: Path) -> None:
        folder = cache_dir.resolve()
        self.path = folder.with_name(folder.name + ".ledger.jsonl")
        self.calls, self._sum, self._offset = 0, 0.0, 0

    def add(self, clip: str, model: str, cost: float, status: str) -> None:
        call = {"time": time.time(), "id": clip, "model": model, "cost_usd": cost, "status": status}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(call, ensure_ascii=False) + "\n")

    def total(self) -> float:
        """Everything spent on this cache folder. Reads only what is new, other processes' calls included."""
        try:
            with self.path.open("rb") as f:
                f.seek(self._offset)
                new = f.read()
        except FileNotFoundError:
            return self._sum
        new = new[:new.rfind(b"\n") + 1]  # another process may be half way through a line
        try:
            costs = [float(json.loads(x)["cost_usd"]) for x in new.splitlines() if x.strip()]
        except (ValueError, KeyError, TypeError):
            sys.exit(f"{self.path} has an unreadable line, so the cap cannot be kept; repair that line first")
        self._offset += len(new)
        self.calls += len(costs)
        self._sum += sum(costs)
        return self._sum


class Budget:
    """Money is reserved before a call and settled after it, so parallel calls cannot pass the cap.

    The cap covers the ledger's total. `spent` is this run's part of it.
    """

    def __init__(self, cap: float, ledger: Ledger) -> None:
        self.cap, self.ledger, self.spent, self.reserved = cap, ledger, 0.0, 0.0
        self.stopped, self.reason = False, ""  # stopped without a reason: the cap
        self._cond = threading.Condition()

    def reserve(self, usd: float) -> bool:
        with self._cond:
            while not self.stopped and self.ledger.total() + self.reserved + usd > self.cap:
                if self.reserved <= 1e-12:  # nothing in flight that could still come in under its reserve
                    self.stopped = True
                    break
                self._cond.wait()
            if self.stopped:
                self._cond.notify_all()
                return False
            self.reserved += usd
            return True

    def settle(self, reserved: float, spent: float, clip: str, model: str, status: str) -> None:
        with self._cond:
            self.reserved -= reserved
            self.spent += spent
            try:
                self.ledger.add(clip, model, spent, status)
            except OSError as e:  # money that cannot be written down must not be spent
                self.stopped = True
                self.reason = self.reason or f"cannot write the ledger ({type(e).__name__})"
                raise
            finally:
                self._cond.notify_all()

    def stop(self, reason: str) -> None:
        with self._cond:
            self.stopped, self.reason = True, self.reason or reason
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


def prompt_for(language: str, prompt: str = PROMPT) -> str:
    name, script = LANGUAGES[language]
    return prompt.format(language=name, script=script)


def in_script(text: str, language: str) -> bool:
    """Whether most letters are in the language's own script. Always true for English.

    Not counted: digits, punctuation, our [unclear] and [no speech], and short runs of capitals (GB, AM, UPI),
    because the prompt asks for those.
    """
    letters = SCRIPTS.get(LANGUAGES[language][1])
    if letters is None:
        return True
    text = re.sub(r"\[(unclear|no speech)\]|\b[A-Z]{1,4}\b", "", text)
    count = [letters[0] <= c <= letters[1] for c in text if unicodedata.category(c)[0] in "LM"]
    return not count or 2 * sum(count) > len(count)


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
        self._limited, self._pause = 0, 0.0  # 429 answers in a row over the run, and how long to wait now
        self._lock = threading.Lock()
        self._one_at_a_time = threading.Lock()  # held by each request sent while rate-limited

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

    def save(self, key: str, entry: dict[str, Any]) -> None:
        path = self.cache_dir / f"{key}.json"
        if path.exists():  # --retry-failed: the first answer was paid for too
            write_atomic(path.with_name(f"{key}.{time.time_ns()}.old"), path.read_text(encoding="utf-8"))
        write_atomic(path, json.dumps(entry, ensure_ascii=False, indent=1))

    def transcribe(self, audio: bytes, language: str, clip: str = "", again: bool = False,
                   offline: bool = False) -> str:
        """The transcript, or `Failed`. The cache is used unless `again`; `offline` raises `NeedsCall`."""
        text = read_answer(self.ask(audio, language, prompt_for(language), clip, again, offline))
        if in_script(text, language):
            return text
        try:
            second = read_answer(self.ask(audio, language, prompt_for(language, STRICT_PROMPT), clip,
                                          offline=offline))
        except Failed as e:
            if e.status == "not_sent":  # the next run asks
                raise
            return WrongScript(text)
        return second if in_script(second, language) and not blank(second) else WrongScript(text)

    def ask(self, audio: bytes, language: str, prompt: str, clip: str, again: bool = False,
            offline: bool = False) -> dict[str, Any]:
        """The cache entry for this audio and prompt, after a paid call if there is none yet."""
        key = cache_key(audio, self.model, prompt)
        entry = None if again else self.cached(key)
        if entry is not None:
            return entry
        if offline:
            raise NeedsCall
        wav, seconds = as_pcm16(audio)
        max_tokens = 512 + int(60 * seconds)
        estimate = (seconds * AUDIO_TOKENS_PER_S * self.prices["audio"] + PROMPT_TOKENS * self.prices["text"]
                    + max_tokens * self.prices["out"])
        entry = {
            "model": self.model, "language": language, "audio_sha256": hashlib.sha256(audio).hexdigest(),
            "seconds": round(seconds, 3), "effort": self.effort,
        }
        try:
            answer, cost = self._post(self.body(wav, prompt, max_tokens), estimate, clip)
        except Unreadable as e:
            entry |= {"cost_usd": e.cost, "time": time.time(), "unreadable": e.detail, "raw": e.raw}
        else:
            choice = first_choice(answer)
            message = choice.get("message") or {}
            entry |= {
                "served_by": answer.get("model"), "provider": answer.get("provider"),
                "usage": answer.get("usage"), "cost_usd": cost, "time": time.time(),
                "answer": {
                    "content": self.clean(message.get("content")),
                    "refusal": self.clean(message.get("refusal")),
                    "finish_reason": choice.get("finish_reason"),
                    "native_finish_reason": choice.get("native_finish_reason"),
                },
            }
        self.save(key, entry)
        return entry

    def _post(self, body: dict[str, Any], estimate: float, clip: str = "") -> tuple[dict[str, Any], float]:
        """A readable answer and its cost, or `Failed`. Sends again only where that can help."""
        last, wait, unanswered, upstream = Failed("network"), 0.0, 0, 0
        for attempt in range(ATTEMPTS):
            limited = self._limited
            if limited:  # one request at a time, each after a pause, until one gets through
                with self._one_at_a_time:
                    limited = self._limited
                    if limited and not self.budget.stopped:
                        self.sleep(self._pause)
                    code, data, cost, last, retry_after = self._send(body, estimate, clip, limited)
            else:
                if attempt:
                    self.sleep(wait)
                code, data, cost, last, retry_after = self._send(body, estimate, clip, limited)
            if code == 200:
                return data, cost
            if code is None or code in TIMEOUT_CODES or last.broke_off:
                unanswered += 1
                if unanswered >= UNANSWERED_SENDS:
                    raise last
            elif last.upstream:
                upstream += 1
                if upstream >= UNANSWERED_SENDS:
                    raise last
            elif code and code != 429 and code < 500:
                raise last
            if self.budget.reason:  # stopped, by this answer or by another clip's
                raise last
            wait = max(min(60.0, 2.0 ** (attempt + 1)), retry_after)
        raise last

    def _send(self, body: dict[str, Any], estimate: float, clip: str,
              limited_before: int) -> tuple[int | None, dict[str, Any], float, Failed, float]:
        """One request, settled and in the ledger: code, answer, cost, failure, seconds to wait.

        The code is 200 for a usable answer, None for a request that got no answer, 0 for one that never left.
        """
        if not self.budget.reserve(estimate):
            raise Failed("not_sent", self.budget.reason or "the spending cap was reached")
        cost, status = estimate, "network"  # until the bill is known: a broken call may have been charged
        try:
            try:
                r = self.http.post(f"{API}/chat/completions", json=body,
                                   headers={"Authorization": f"Bearer {self._key}"})
            except NEVER_SENT as e:
                cost = 0.0
                return 0, {}, cost, Failed("network", type(e).__name__), 0.0
            except httpx.HTTPError as e:
                return None, {}, cost, Failed("network", type(e).__name__), 0.0
            data = parse(r)
            code, message = outcome(r, data)
            billed = bill(data)
            if billed is not None:
                cost = billed
            elif code in {*ACCOUNT_ERRORS, 429} or (r.status_code != 200 and code not in TIMEOUT_CODES):
                cost = 0.0  # turned away before the model ran
            retry_after = seconds_to_wait(r)
            self._count_rate_limit(code, limited_before, retry_after)
            if code == 200:
                if not readable(data):
                    status = "bad_response"
                    detail = "no transcript in the answer" if data else "the answer is not a JSON object"
                    raise Unreadable(detail, self.clean(r.text), cost)
                status = "answered"
                return code, data, cost, Failed(status), 0.0
            status = f"http_{code}"
            failure = Failed(status, self.clean(message))
            failure.broke_off = r.status_code == 200 and broke_off(data)
            failure.upstream = r.status_code == 200 and code >= 500
            if code in ACCOUNT_ERRORS:
                self.budget.stop(f"HTTP {code} from OpenRouter: {failure.detail or 'key or credit refused'}")
            return code, data, cost, failure, retry_after
        finally:  # after any stop, so that no waiting call slips through in between
            self.budget.settle(estimate, cost, clip, self.model, status)

    def _count_rate_limit(self, code: int, limited_before: int, retry_after: float) -> None:
        with self._lock:
            if code != 429:
                self._limited = 0
                return
            if self._limited == limited_before:  # requests that were in flight together count once
                self._limited += 1
            self._pause = max(min(60.0, 2.0 ** self._limited), retry_after)
            if self._limited >= RATE_LIMIT_STOP:
                self.budget.stop(f"HTTP 429 from OpenRouter {self._limited} times in a row")

    def clean(self, text: Any) -> str:
        return str(text or "").replace(self._key, "<key>")


def parse(r: httpx.Response) -> dict[str, Any]:
    try:
        data = r.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def first_choice(data: dict[str, Any]) -> dict[str, Any]:
    choices = data.get("choices")
    return choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}


def readable(data: dict[str, Any]) -> bool:
    choice = first_choice(data)
    return bool(choice) and isinstance(choice.get("message") or {}, dict)


def bill(data: dict[str, Any]) -> float | None:
    """What the API says the call cost, or None if it does not say."""
    usage = data.get("usage")
    try:
        cost = float(usage["cost"])
    except (KeyError, TypeError, ValueError):
        return None
    return cost if 0 <= cost < float("inf") else None


def broke_off(data: dict[str, Any]) -> bool:
    """Whether the model began an answer and did not finish it. A filter that stopped it is another matter."""
    choice = first_choice(data)
    ended = choice.get("finish_reason") == "error" and not blocked(choice.get("native_finish_reason"))
    return bool(ended or choice.get("error"))


def outcome(r: httpx.Response, data: dict[str, Any]) -> tuple[int, Any]:
    """The code that counts, and the error message. A 200 can carry an error in its body."""
    choice = first_choice(data)
    error = data.get("error") or choice.get("error")
    if broke_off(data) and not error:
        # The text so far looks like a whole transcript, so it must not be used.
        error = {"message": "the answer broke off"}
    if r.status_code == 200 and not error:
        return 200, ""
    error = error if isinstance(error, dict) else {"message": error}
    code = r.status_code
    if code == 200:
        try:
            code = int(error.get("code") or 502)
        except (TypeError, ValueError):
            code = 502
        if code < 400:
            code = 502
    return code, error.get("message")


def seconds_to_wait(r: httpx.Response) -> float:
    try:
        return max(0.0, min(120.0, float(r.headers.get("retry-after", 0))))
    except ValueError:
        return 0.0


def blocked(native_finish_reason: Any) -> bool:
    """Google's filters can also stop an answer half way: the text so far then looks like a transcript."""
    return str(native_finish_reason).upper() in BLOCKED


def read_answer(entry: dict[str, Any]) -> str:
    """The transcript in a cache entry, or `Failed`. Judged on reading, so a new rule needs no new call."""
    if "unreadable" in entry:
        raise Failed("bad_response", entry["unreadable"])
    answer = entry["answer"]
    text, refusal = answer["content"].strip(), answer["refusal"]
    reason, native = answer["finish_reason"], answer["native_finish_reason"]
    if refusal or reason == "content_filter" or blocked(native) or REFUSAL.search(text):
        raise Failed("refused", refusal or text or f"finish reason {native}")
    if reason == "length":
        raise Failed("truncated", text)  # nearly always a loop
    if not text:
        raise Failed("empty", f"finish reason {native}")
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


def run(rows: list[dict[str, Any]], out: Path, judge: Judge, concurrency: int,
        retry_failed: bool = False) -> int:
    """Transcribe, write the two files, print a summary, return the exit code."""
    groups: dict[str, list[dict[str, Any]]] = {}  # equal audio in the same language is sent once
    for r in rows:
        key = cache_key(r["path"].read_bytes(), judge.model, prompt_for(r["language"]))
        groups.setdefault(key, []).append(r)
    got: dict[str, str | Failed] = {}
    todo = []
    for key, same in groups.items():
        try:
            got[key] = judge.transcribe(same[0]["path"].read_bytes(), same[0]["language"],
                                        offline=True)
        except NeedsCall:
            todo.append((key, same[0], False))
        except Failed as e:
            if retry_failed:
                todo.append((key, same[0], True))
            else:
                got[key] = e
    print(f"{len(rows)} clips: {len(got)} answers cached, {len(todo)} to ask for", flush=True)

    def work(item: tuple[str, dict[str, Any], bool]) -> None:
        key, r, again = item
        try:
            got[key] = judge.transcribe(r["path"].read_bytes(), r["language"], r["id"], again)
        except Failed as e:
            got[key] = e
            if e.status != "not_sent":
                print(f"{r['id']}: {e.status} {e.detail[:120]}", flush=True)
        except BaseException as e:  # such as a full disk: an answer that cannot be kept must not be bought
            judge.budget.stop(f"{type(e).__name__} while handling {r['id']}")
            raise

    if todo:
        judge.look_up_model()
        with ThreadPoolExecutor(concurrency) as pool:
            jobs = [pool.submit(work, item) for item in todo]
            try:
                for j in jobs:
                    j.result()
            except BaseException:  # Ctrl-C: let the calls in flight finish, send no more
                judge.budget.stop("the run was interrupted")
                write_outputs(rows, groups, got, out, judge.model)
                raise
    texts, failed = write_outputs(rows, groups, got, out, judge.model)
    print(f"{len(texts)} transcripts in {out}; {len(failed)} without one"
          + (f", see {failed_path(out)}" if failed else ""))
    print(f"not made out at all ([unclear] or [no speech]): {sum(map(blank, texts.values()))}")
    if wrong := sum(isinstance(t, WrongScript) for t in texts.values()):
        print(f"still in the wrong script after a second request (flagged wrong_script): {wrong}")
    print(f"spent in this run: US${judge.budget.spent:.5f} of US${judge.budget.cap:.2f}")
    total = judge.budget.ledger.total()
    print(f"spent in all runs on this cache folder: US${total:.5f} ({judge.budget.ledger.path})")
    print_wer(rows, texts, judge.model)
    if judge.budget.reason:
        print(f"stopped: {judge.budget.reason}. What was done is kept; once this is fixed, "
              "run the same command again to go on")
        return 4
    if any(f["status"] == "not_sent" for f in failed):
        print(f"stopped at the cap: all runs so far have spent US${total:.5f} of --max-usd "
              f"{judge.budget.cap:g}; to go on, run the same command with a higher --max-usd")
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
    lines: list[dict[str, Any]] = [{"id": i, "model": model, "text": t} for i, t in texts.items()]
    for line in lines:
        if isinstance(line["text"], WrongScript):
            line["wrong_script"] = True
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
    argv = sys.argv[1:] if argv is None else argv
    needed = "--ledger-total" not in argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-dir", type=Path, required=needed)
    ap.add_argument("--manifest", type=Path, required=needed)
    ap.add_argument("--out", type=Path, required=needed)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-usd", type=float, default=0.60,
                    help="cap for all runs on this cache folder together, this one included (default 0.60)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "cache" / "openrouter_judge")
    ap.add_argument("--env-file", type=Path, default=ROOT / ".env")
    ap.add_argument("--retry-failed", action="store_true",
                    help="ask and pay again for clips whose cached answer was no transcript")
    ap.add_argument("--ledger-total", action="store_true",
                    help="print what all runs on this cache folder have spent, and exit")
    a = ap.parse_args(argv)
    ledger = Ledger(a.cache_dir)
    total = ledger.total()  # also refuses to start on a ledger it cannot read
    if a.ledger_total:
        print(f"US${total:.5f} in {ledger.calls} calls ({ledger.path})")
        return 0
    rows = read_manifest(a.manifest, a.audio_dir)
    check_out(a.out, a.model)
    judge = Judge(read_key(a.env_file), a.model, Budget(a.max_usd, ledger), a.cache_dir, transport, sleep)
    with judge.http:
        return run(rows, a.out, judge, max(1, a.concurrency), a.retry_failed)


if __name__ == "__main__":
    sys.exit(main())
