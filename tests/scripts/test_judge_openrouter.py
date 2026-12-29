"""The OpenRouter judge, offline: a fake transport stands in for the API."""

import base64
import importlib.util
import io
import json
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


jo = load("judge_openrouter")

KEY = "sk-or-very-secret-value"
MODELS = {"data": [
    {"id": jo.MODEL, "architecture": {"input_modalities": ["text", "audio"]},
     "pricing": {"prompt": "0.0000003", "completion": "0.0000025", "audio": "0.0000003"},
     "reasoning": {"supported_efforts": ["high", "medium", "low", "minimal"]}},
    {"id": "some/text-only", "architecture": {"input_modalities": ["text"]},
     "pricing": {"prompt": "0.1", "completion": "0.1"}},
]}


def answer(text="नमस्ते", cost=0.0005, finish="stop", native="STOP", **message):
    return httpx.Response(200, json={
        "model": jo.MODEL, "usage": {"cost": cost},
        "choices": [{"finish_reason": finish, "native_finish_reason": native,
                     "message": {"content": text, **message}}],
    })


class Api:
    """Answers completions with `reply(n, request)`, n counting from 0, and remembers the requests."""

    def __init__(self, reply=lambda n, request: answer()):
        self.reply, self.posts, self.gets, self.lock = reply, [], 0, threading.Lock()

    def __call__(self, request):
        if request.method == "GET":
            self.gets += 1
            return httpx.Response(200, json=MODELS)
        with self.lock:
            n = len(self.posts)
            self.posts.append(request)
        return self.reply(n, request)


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (tmp_path / "env").write_text(f'OTHER=1\nOPENROUTER_API_KEY="{KEY}"\n')

    class Bench:
        dir, out, slept = tmp_path, tmp_path / "out.jsonl", []

        def clips(self, n, language="hi-IN", subtype="PCM_16", **extra):
            rows = []
            for i in range(n):
                sf.write(tmp_path / f"{i}.wav", np.full(16000, (i + 1) / 100), 16000, subtype=subtype)
                rows.append({"id": f"c{i}", "path": f"{i}.wav", "language": language, **extra})
            self.manifest(rows)

        def manifest(self, rows):
            (tmp_path / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

        def run(self, api, *more):
            args = ["--audio-dir", tmp_path, "--manifest", tmp_path / "m.jsonl", "--out", self.out,
                    "--cache-dir", tmp_path / "cache", "--env-file", tmp_path / "env", "--concurrency", 1,
                    *more]
            return jo.main([str(a) for a in args], httpx.MockTransport(api), self.slept.append)

        def rows(self, failed=False):
            path = jo.failed_path(self.out) if failed else self.out
            return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

        def ledger(self):
            path = tmp_path / "cache.ledger.jsonl"
            return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    return Bench()


def test_request_shape_and_output(bench):
    bench.clips(1, language="gu-IN", text="REFERENCE", say="also private")
    api = Api(lambda n, r: answer(" આઠ વાગે \n"))
    assert bench.run(api) == 0
    assert bench.rows() == [{"id": "c0", "model": jo.MODEL, "text": "આઠ વાગે"}]
    assert not jo.failed_path(bench.out).exists()

    request = api.posts[0]
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert not {"http-referer", "referer", "x-title"} & set(request.headers)
    body = json.loads(request.content)
    assert (body["model"], body["temperature"], body["seed"]) == (jo.MODEL, 0, 0)
    assert body["reasoning"] == {"effort": "minimal"}
    assert body["provider"] == {"require_parameters": True}
    text, audio = body["messages"][0]["content"]
    assert "Gujarati script" in text["text"] and "number in words" in text["text"]
    assert audio["input_audio"]["format"] == "wav"
    assert base64.b64decode(audio["input_audio"]["data"]) == (bench.dir / "0.wav").read_bytes()
    assert b"REFERENCE" not in request.content and b"private" not in request.content


def test_float_audio_is_sent_as_pcm16(bench):
    bench.clips(1, subtype="FLOAT")
    api = Api()
    assert bench.run(api) == 0
    sent = json.loads(api.posts[0].content)["messages"][0]["content"][1]["input_audio"]["data"]
    info = sf.info(io.BytesIO(base64.b64decode(sent)))
    assert (info.subtype, info.samplerate, info.frames) == ("PCM_16", 16000, 16000)


def test_second_run_makes_no_call(bench):
    bench.clips(3)
    assert bench.run(Api()) == 0
    first = bench.out.read_text()
    bench.out.unlink()
    again = Api()
    assert bench.run(again) == 0
    assert (again.posts, again.gets) == ([], 0)
    assert bench.out.read_text() == first


def test_cache_key_covers_audio_model_and_language():
    keys = {jo.cache_key(a, m, jo.prompt_for(lang))
            for a in (b"1", b"2") for m in ("x", "y") for lang in ("hi-IN", "mr-IN")}
    assert len(keys) == 8


def test_equal_audio_is_sent_once(bench):
    bench.clips(1)
    row = {"path": "0.wav", "language": "hi-IN"}
    bench.manifest([{"id": "a", **row}, {"id": "b", **row}])
    api = Api()
    assert bench.run(api) == 0
    assert len(api.posts) == 1
    assert [r["id"] for r in bench.rows()] == ["a", "b"]


@pytest.mark.parametrize("concurrency", [1, 4])
def test_cap_stops_and_the_next_run_resumes(bench, capsys, concurrency):
    bench.clips(8)
    api = Api(lambda n, r: answer(cost=0.0010))
    assert bench.run(api, "--max-usd", "0.005", "--concurrency", concurrency) == 3
    done = len(api.posts)
    assert 1 <= done < 8 and done * 0.0010 <= 0.005
    assert len(bench.rows()) == done
    assert {r["status"] for r in bench.rows(failed=True)} == {"not_sent"}
    assert "stopped at the cap" in capsys.readouterr().out

    rest = Api()
    assert bench.run(rest) == 0
    assert len(rest.posts) == 8 - done
    assert [r["id"] for r in bench.rows()] == [f"c{i}" for i in range(8)]


def test_nothing_is_sent_when_one_call_could_pass_the_cap(bench):
    bench.clips(1)
    api = Api()
    assert bench.run(api, "--max-usd", "0.0005") == 3
    assert api.posts == []


def test_an_answer_without_a_bill_counts_as_the_full_reserve(tmp_path):
    budget = jo.Budget(1.0, jo.Ledger(tmp_path / "cache"))
    no_bill = {"choices": [{"message": {"content": "x"}}]}
    judge = jo.Judge(KEY, jo.MODEL, budget, tmp_path / "cache",
                     httpx.MockTransport(lambda r: httpx.Response(200, json=no_bill)))
    judge._post({}, 0.25)
    assert budget.spent == 0.25 and budget.reserved == 0


def test_retries_429_and_5xx_with_backoff(bench):
    bench.clips(1)
    replies = [httpx.Response(429, headers={"retry-after": "9"}, json={"error": {"code": 429}}),
               httpx.Response(503, text="<html>"),
               httpx.Response(200, json={"error": {"code": 502, "message": "upstream"}}),
               answer("ठी", finish="error", native="OTHER"),
               answer("ठीक")]
    api = Api(lambda n, r: replies[n])
    assert bench.run(api) == 0
    assert bench.rows()[0]["text"] == "ठीक"
    assert bench.slept == [9, 4, 8, 16]


def raising(error):
    def reply(n, request):
        raise error("broken", request=request)
    return reply


@pytest.mark.parametrize("reply, status", [
    (raising(httpx.ReadTimeout), "network"),
    (raising(httpx.RemoteProtocolError), "network"),
    (lambda n, r: httpx.Response(504, text="<html>"), "http_504"),
    (lambda n, r: httpx.Response(200, json={"error": {"code": 524, "message": "x"}}), "http_524"),
])
def test_an_unanswered_request_is_sent_again_once_and_counted_as_paid(bench, reply, status):
    bench.clips(1)
    api = Api(reply)
    assert bench.run(api) == 1
    assert len(api.posts) == 2
    assert bench.rows() == [] and bench.rows(failed=True)[0]["status"] == status
    # 1 s of audio, 400 prompt tokens and the most the model may write, at the listed prices
    worst = 35 * 0.0000003 + 400 * 0.0000003 + 572 * 0.0000025
    assert [(x["cost_usd"], x["status"]) for x in bench.ledger()] == [(pytest.approx(worst), status)] * 2


def test_a_request_that_never_left_costs_nothing_and_is_not_cached(bench):
    bench.clips(1)
    api = Api(raising(httpx.ConnectError))
    assert bench.run(api) == 1
    assert len(api.posts) == jo.ATTEMPTS
    assert {x["cost_usd"] for x in bench.ledger()} == {0}
    assert bench.rows() == [] and bench.rows(failed=True)[0]["status"] == "network"
    assert bench.run(Api()) == 0  # asked again, and the failure file is gone
    assert bench.rows(failed=True) == []


def test_other_errors_are_recorded_and_the_run_goes_on(bench):
    bench.clips(3)
    api = Api(lambda n, r: httpx.Response(400, json={"error": {"code": 400, "message": "bad clip"}})
              if n == 1 else answer())
    assert bench.run(api) == 1
    assert len(api.posts) == 3
    assert [r["id"] for r in bench.rows()] == ["c0", "c2"]
    assert bench.rows(failed=True) == [
        {"id": "c1", "model": jo.MODEL, "status": "http_400", "detail": "bad clip"}]


@pytest.mark.parametrize("in_body", [False, True])
@pytest.mark.parametrize("code", [401, 402, 403])
def test_an_account_error_stops_the_whole_run(bench, capsys, code, in_body):
    bench.clips(20)
    error = {"error": {"code": code, "message": "no"}}
    api = Api(lambda n, r: answer() if n == 0 else httpx.Response(200 if in_body else code, json=error))
    assert bench.run(api) == 4
    assert len(api.posts) == 2
    assert f"stopped: HTTP {code} from OpenRouter: no" in capsys.readouterr().out
    assert [r["id"] for r in bench.rows()] == ["c0"]
    assert [r["status"] for r in bench.rows(failed=True)] == [f"http_{code}"] + ["not_sent"] * 18
    assert bench.ledger()[1]["cost_usd"] == 0

    rest = Api()
    assert bench.run(rest) == 0
    assert len(rest.posts) == 19 and len(bench.rows()) == 20


def test_an_account_error_with_calls_in_flight_starts_no_more(bench):
    bench.clips(20)
    api = Api(lambda n, r: httpx.Response(401, json={"error": {"code": 401, "message": "no"}}))
    assert bench.run(api, "--concurrency", 4) == 4
    assert len(api.posts) <= 4


@pytest.mark.parametrize("concurrency", [1, 4])
def test_repeated_429_backs_off_and_stops_the_run(bench, capsys, concurrency):
    bench.clips(20)
    api = Api(lambda n, r: httpx.Response(429, json={"error": {"code": 429, "message": "slow down"}}))
    assert bench.run(api, "--concurrency", concurrency) == 4
    assert len(api.posts) <= jo.RATE_LIMIT_STOP + concurrency - 1
    assert bench.slept[:4] == [2, 4, 8, 16]
    assert "stopped: HTTP 429 from OpenRouter 5 times in a row" in capsys.readouterr().out
    assert {r["status"] for r in bench.rows(failed=True)} == {"http_429", "not_sent"}
    assert bench.run(Api()) == 0


def test_429_now_and_then_does_not_stop_the_run(bench):
    bench.clips(12)
    api = Api(lambda n, r: answer() if n % 2 else httpx.Response(429, json={}))
    assert bench.run(api) == 0
    assert len(api.posts) == 24


@pytest.mark.parametrize("body", [
    b"<html>oops " + KEY.encode(), b"", b"[1]", b'{"id": "x"}', b'{"choices": []}', b'{"choices": ["x"]}',
    b'{"choices": [{"message": "x"}], "usage": "x"}',
])
def test_an_unreadable_answer_is_kept_and_not_bought_again(bench, body):
    bench.clips(2)
    api = Api(lambda n, r: answer() if n else httpx.Response(200, content=body))
    assert bench.run(api) == 1
    assert len(api.posts) == 2
    failed = bench.rows(failed=True)
    assert [(r["id"], r["status"]) for r in failed] == [("c0", "bad_response")] and failed[0]["detail"]
    assert bench.ledger()[0]["cost_usd"] > 0  # no bill, so the worst case
    kept = [e for e in (json.loads(p.read_text()) for p in (bench.dir / "cache").iterdir()) if "raw" in e]
    assert [e["raw"] for e in kept] == [body.decode().replace(KEY, "<key>")]

    again = Api()
    assert bench.run(again) == 1
    assert again.posts == [] and bench.rows(failed=True) == failed
    assert bench.run(again, "--retry-failed") == 0
    assert len(again.posts) == 1 and len(bench.rows()) == 2
    assert len(list((bench.dir / "cache").glob("*.old"))) == 1  # the first answer is still there


def test_the_ledger_has_every_call(bench):
    bench.clips(2)
    replies = [httpx.Response(503, text="x"), answer(cost=0.0004), answer("", cost=0.0003)]
    assert bench.run(Api(lambda n, r: replies[n])) == 1
    ledger = bench.ledger()
    assert [(x["id"], x["model"], x["cost_usd"], x["status"]) for x in ledger] == [
        ("c0", jo.MODEL, 0, "http_503"), ("c0", jo.MODEL, 0.0004, "answered"),
        ("c1", jo.MODEL, 0.0003, "answered")]
    assert all(x["time"] > 0 for x in ledger)


def test_three_runs_share_one_cap(bench):
    sent = 0
    for i in range(3):
        bench.clips(12)
        rows = [json.loads(x) for x in (bench.dir / "m.jsonl").read_text().splitlines()]
        bench.manifest(rows[4 * i:4 * i + 4])
        bench.out = bench.dir / f"out{i}.jsonl"
        api = Api(lambda n, r: answer(cost=0.0010))
        code = bench.run(api, "--max-usd", "0.007")
        sent += len(api.posts)
    assert code == 3
    assert 5 <= sent <= 7 and sum(x["cost_usd"] for x in bench.ledger()) <= 0.007


def test_the_cap_sees_calls_another_process_makes_meanwhile(bench):
    bench.clips(4)

    def reply(n, request):
        jo.Ledger(bench.dir / "cache").add("other", "m", 0.5, "answered")
        return answer()

    api = Api(reply)
    assert bench.run(api, "--max-usd", "0.4") == 3
    assert len(api.posts) == 1


def test_ledger_total_prints_and_exits(bench, capsys):
    bench.clips(3)
    assert bench.run(Api()) == 0
    capsys.readouterr()
    assert jo.main(["--ledger-total", "--cache-dir", str(bench.dir / "cache")]) == 0
    assert capsys.readouterr().out.startswith("US$0.00150 in 3 calls")


def test_a_broken_ledger_or_a_full_disk_stops_the_spending(bench, monkeypatch):
    bench.clips(5)
    (bench.dir / "cache.ledger.jsonl").write_text('{"cost_usd": 0.1}\n{"cost_\n')
    api = Api()
    with pytest.raises(SystemExit, match="unreadable line"):
        bench.run(api)
    assert api.posts == []

    (bench.dir / "cache.ledger.jsonl").unlink()

    def full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(jo.Judge, "save", full)
    with pytest.raises(OSError, match="disk full"):
        bench.run(api)
    assert len(api.posts) == 1


@pytest.mark.parametrize("reply, status", [
    (dict(text=""), "empty"),
    (dict(text=None), "empty"),
    (dict(text=None, refusal="no"), "refused"),
    (dict(text="", finish="content_filter"), "refused"),
    (dict(text="I'm sorry, but I cannot transcribe this audio."), "refused"),
    (dict(text="शून्य शून्य शून्य", finish="length"), "truncated"),
    (dict(text="", native="SAFETY"), "refused"),
    (dict(text="पॉ", finish="error", native="SAFETY"), "refused"),
])
def test_no_usable_answer_is_never_a_transcript(bench, reply, status):
    bench.clips(1)
    assert bench.run(Api(lambda n, r: answer(**reply))) == 1
    assert bench.rows() == []
    assert bench.rows(failed=True)[0]["status"] == status
    again = Api()  # it was paid for, so it is not asked again
    assert bench.run(again) == 1
    assert again.posts == [] and bench.rows(failed=True)[0]["status"] == status


@pytest.mark.parametrize("text", ["[unclear]", "[no speech]", "[unclear] [unclear]."])
def test_a_clip_that_was_not_made_out_is_kept_and_counted(bench, capsys, text):
    bench.clips(2)
    assert bench.run(Api(lambda n, r: answer(text if n else "नौ [unclear]"))) == 0
    assert bench.rows()[1]["text"] == text
    assert "[no speech]): 1" in capsys.readouterr().out


ROMAN = "aapla number nau aath saat aahe"


@pytest.mark.parametrize("language, good", [
    ("hi-IN", "आपका नंबर नौ है"), ("mr-IN", "आपला नंबर नऊ आहे"), ("gu-IN", "તમારો નંબર નવ છે")])
def test_a_romanised_answer_is_asked_for_once_more(bench, language, good):
    bench.clips(1, language=language)
    api = Api(lambda n, r: answer(good if n else ROMAN, cost=0.0005))
    assert bench.run(api) == 0
    assert bench.rows() == [{"id": "c0", "model": jo.MODEL, "text": good}]
    first, second = (json.loads(p.content)["messages"][0]["content"][0]["text"] for p in api.posts)
    assert f"in {jo.LANGUAGES[language][1]} script, never in Latin letters" in second
    assert len(second) < len(first)
    assert [x["cost_usd"] for x in bench.ledger()] == [0.0005] * 2
    again = Api()
    assert bench.run(again) == 0
    assert again.posts == [] and bench.rows()[0]["text"] == good


@pytest.mark.parametrize("second", [
    "aapla number", "", "[no speech]", "તમારો નંબર નવ છે"])
def test_a_clip_that_stays_in_the_wrong_script_is_flagged(bench, capsys, second):
    bench.clips(1, language="mr-IN")
    api = Api(lambda n, r: answer(second if n else ROMAN))
    assert bench.run(api) == 0
    assert bench.rows() == [{"id": "c0", "model": jo.MODEL, "text": ROMAN, "wrong_script": True}]
    assert "flagged wrong_script): 1" in capsys.readouterr().out
    again = Api()
    assert bench.run(again) == 0
    assert (len(api.posts), again.posts) == (2, []) and bench.rows()[0]["wrong_script"] is True


def test_the_second_request_counts_against_the_cap(bench):
    bench.clips(1)
    api = Api(lambda n, r: answer(ROMAN, cost=0.0010))
    assert bench.run(api, "--max-usd", "0.002") == 3
    assert len(api.posts) == 1 and bench.rows(failed=True)[0]["status"] == "not_sent"
    rest = Api()
    assert bench.run(rest) == 0  # only the second request is left to make
    assert len(rest.posts) == 1 and bench.rows()[0]["text"] == "नमस्ते"


@pytest.mark.parametrize("text, language, ok", [
    ("GB 70 T 5115 છે", "gu-IN", True),
    ("W K D 7 2 9", "hi-IN", True),  # capitals are what the prompt asks for
    ("W seven K two D nine", "hi-IN", False),
    ("[unclear]", "hi-IN", True),
    ("7850", "mr-IN", True),
    ("payment ₹500 हुआ successfully", "hi-IN", False),
    ("आपका payment ५०० रुपये का हो गया", "hi-IN", True),
    ("pay two hundred", "en-IN", True),
])
def test_what_counts_as_the_right_script(text, language, ok):
    assert jo.in_script(text, language) is ok


def test_speech_that_starts_with_sorry_is_kept(bench):
    bench.clips(1, language="en-IN")
    assert bench.run(Api(lambda n, r: answer("Sorry, I can't hear you, please repeat the amount."))) == 0


def test_unreadable_audio_fails_that_clip_only(bench):
    bench.clips(2)
    (bench.dir / "0.wav").write_bytes(b"not a wav")
    assert bench.run(Api()) == 1
    assert bench.rows(failed=True)[0]["status"] == "bad_audio"
    assert [r["id"] for r in bench.rows()] == ["c1"]


def test_the_key_never_shows(bench, capsys, caplog):
    caplog.set_level("DEBUG")
    bench.clips(4)
    leaks = [httpx.Response(400, json={"error": {"code": 400, "message": f"bad key {KEY}"}}),
             answer(None, refusal=f"no {KEY}"), answer(),
             httpx.Response(200, json={"error": {"code": 403, "message": f"Bearer {KEY}"}})]
    assert bench.run(Api(lambda n, r: leaks[n])) == 4
    shown = capsys.readouterr()
    written = "".join(p.read_text() for p in bench.dir.rglob("*.json*"))
    assert "<key>" in written
    assert KEY not in shown.out + shown.err + caplog.text + written


def test_refuses_bad_input(bench):
    bench.clips(1)
    for model in ("no/such-model", "some/text-only"):
        api = Api()
        with pytest.raises(SystemExit):
            bench.run(api, "--model", model)
        assert api.posts == []
    bench.out.write_text('{"id": "c0", "model": "openai/whisper-large-v3", "text": "x"}\n')
    with pytest.raises(SystemExit, match="another --out"):
        bench.run(Api())
    assert "whisper" in bench.out.read_text()
    (bench.dir / "env").write_text("OPENROUTER_API_KEY=\n")
    bench.out.unlink()
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        bench.run(Api())


def test_wer_uses_the_reference(bench, capsys):
    bench.clips(1, language="en-IN", text="pay two hundred rupees")
    assert bench.run(Api(lambda n, r: answer("pay two thousand rupees"))) == 0
    assert "en-IN: 25.0% (1/4 words, 1 clips)" in capsys.readouterr().out


def test_bench_score_reads_the_output(bench):
    """`natspeak bench score` needs id, model and text on every line, and one model per clip."""
    bench.clips(2)
    assert bench.run(Api(lambda n, r: answer() if n else answer(""))) == 1
    assert all(set(r) == {"id", "model", "text"} and r["text"] for r in bench.rows())


# scripts/check_keys.py

def test_watch_runs_the_paid_check_once_per_key(monkeypatch, capsys):
    ck = load("check_keys")
    keys = iter(["one", "one", "", "one", "two", "two"])
    asked = {"Sarvam": [], "Groq": []}

    def check(label):
        return lambda key: asked[label].append(key) or f"OK   {label}"

    monkeypatch.setattr(ck, "CHECKS", [("Sarvam", "S", check("Sarvam")), ("Groq", "G", check("Groq"))])
    monkeypatch.setattr(ck, "read_env", lambda: {"S": next(keys), "G": "g"})
    monkeypatch.setattr(ck, "kaggle", lambda env: "--   empty")
    monkeypatch.setattr(ck.time, "sleep", lambda s: None)
    monkeypatch.setattr(ck.sys, "argv", ["check_keys.py", "--watch"])
    with pytest.raises(StopIteration):
        ck.main()
    assert asked == {"Sarvam": ["one", "two"], "Groq": ["g"] * 6}
    out = capsys.readouterr().out
    assert "runs once, then only when its key changes" in out
    assert out.count("OK   Sarvam (not re-run: paid check, same key)") == 3


def test_a_single_check_run_is_unchanged(monkeypatch, capsys):
    ck = load("check_keys")
    monkeypatch.setattr(ck, "CHECKS", [("Sarvam", "S", lambda key: "OK   fine")])
    monkeypatch.setattr(ck, "read_env", lambda: {"S": "one"})
    monkeypatch.setattr(ck, "kaggle", lambda env: "--   empty")
    monkeypatch.setattr(ck.sys, "argv", ["check_keys.py"])
    ck.main()
    assert capsys.readouterr().out.splitlines()[1:] == [
        "  Sarvam        OK   fine", "  Kaggle        --   empty"]
