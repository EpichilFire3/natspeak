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

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "judge_openrouter.py"
_spec = importlib.util.spec_from_file_location("judge_openrouter", SCRIPT)
jo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jo)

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


def test_an_answer_without_a_bill_counts_as_the_full_reserve():
    budget = jo.Budget(1.0)
    no_bill = {"choices": [{"message": {"content": "x"}}]}
    judge = jo.Judge(KEY, jo.MODEL, budget, Path("unused"),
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


def test_network_errors_give_up_after_the_last_attempt_and_are_not_cached(bench):
    bench.clips(1)

    def broken(n, request):
        raise httpx.ReadTimeout("timed out", request=request)

    api = Api(broken)
    assert bench.run(api) == 1
    assert len(api.posts) == jo.ATTEMPTS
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


@pytest.mark.parametrize("reply, status", [
    (dict(text=""), "empty"),
    (dict(text=None), "empty"),
    (dict(text=None, refusal="no"), "refused"),
    (dict(text="", finish="content_filter"), "refused"),
    (dict(text="I'm sorry, but I cannot transcribe this audio."), "refused"),
    (dict(text="शून्य शून्य शून्य", finish="length"), "truncated"),
    (dict(text="", native="SAFETY"), "refused"),
    (dict(text="पॉ", finish="error", native="SAFETY"), "refused"),
    (dict(text="aapla number nau aath saat aahe"), "wrong_script"),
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


def test_a_code_in_latin_letters_is_not_the_wrong_script(bench):
    bench.clips(1)
    assert bench.run(Api(lambda n, r: answer("W seven K two D nine"))) == 0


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
    leaks = [httpx.Response(401, json={"error": {"code": 401, "message": f"bad key {KEY}"}}),
             httpx.Response(200, json={"error": {"code": 403, "message": f"Bearer {KEY}"}}),
             answer(None, refusal=f"no {KEY}"), answer()]
    assert bench.run(Api(lambda n, r: leaks[n])) == 1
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
    """`pkit bench score` needs id, model and text on every line, and one model per clip."""
    bench.clips(2)
    assert bench.run(Api(lambda n, r: answer() if n else answer(""))) == 1
    assert all(set(r) == {"id", "model", "text"} and r["text"] for r in bench.rows())
