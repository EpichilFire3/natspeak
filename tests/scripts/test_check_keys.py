"""No key may reach the output of scripts/check_keys.py. Made-up keys, a made-up .env, no network."""

import base64
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

PATH = Path(__file__).resolve().parents[2] / "scripts" / "check_keys.py"
spec = importlib.util.spec_from_file_location("check_keys", PATH)
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)

NAMES = ["SARVAM_API_KEY", "ELEVENLABS_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "HF_TOKEN",
         "OPENROUTER_API_KEY"]
LOGINS = [["KAGGLE_API_TOKEN"], ["KAGGLE_USERNAME", "KAGGLE_KEY"]]


@pytest.fixture(params=LOGINS, ids=["token", "login"])
def keys(request, tmp_path, monkeypatch):
    found = {n: f"fake/{n.lower()}+0123456789" for n in NAMES + request.param}
    (tmp_path / "env").write_text("".join(f'{k}="{v}"\n' for k, v in found.items()))
    monkeypatch.setattr(ck, "ENV", tmp_path / "env")
    monkeypatch.setattr(ck, "SECRETS", set())
    monkeypatch.setattr(ck.sys, "argv", ["check_keys.py"])
    secrets = {k: v for k, v in found.items() if k != "KAGGLE_USERNAME"}
    if "KAGGLE_KEY" in found:
        pair = f"{found['KAGGLE_USERNAME']}:{found['KAGGLE_KEY']}"
        secrets["basic"] = base64.b64encode(pair.encode()).decode()
    return secrets


def answers(monkeypatch, reply):
    for method in ("get", "post"):
        monkeypatch.setattr(ck.httpx, method, lambda url, **kw: reply(httpx.Request("GET", url), kw))


def shown(capsys):
    ck.main()
    out = capsys.readouterr()
    return out.out + out.err


def assert_hidden(text, keys):
    for name, key in keys.items():
        for form in (key, json.dumps(key)[1:-1], key.replace("/", "\\/")):
            assert form[:12] not in text, name



@pytest.mark.parametrize("pad", [0, 120, 135, 145, 150, 155])
@pytest.mark.parametrize("escaped", [False, True])
def test_a_key_in_an_error_answer_is_masked(monkeypatch, capsys, keys, pad, escaped):
    """Also when the line is cut in the middle of the key."""
    def reply(request, kw):
        text = "x" * pad + " " + " ".join(keys.values())
        return httpx.Response(403, text=text.replace("/", "\\/") if escaped else text, request=request)

    answers(monkeypatch, reply)
    text = shown(capsys)
    assert text.count("FAIL HTTP 403") == 7
    assert_hidden(text, keys)


def test_a_key_in_an_exception_is_masked(monkeypatch, capsys, keys):
    def reply(request, kw):
        raise httpx.LocalProtocolError(f"Illegal header value {' '.join(keys.values()).encode()!r}")

    answers(monkeypatch, reply)
    text = shown(capsys)
    assert text.count("FAIL LocalProtocolError") == 7
    assert_hidden(text, keys)


def test_a_key_in_a_good_answer_is_masked(monkeypatch, capsys, keys):
    everything = " ".join(keys.values())

    def reply(request, kw):
        return httpx.Response(200, request=request, json={
            "tier": everything, "data": {"usage": everything}, "models": [{"name": f"tts {everything}"}],
            "auth": {"accessToken": {"role": everything}}, "audios": [""]})

    answers(monkeypatch, reply)
    text = shown(capsys)
    assert text.count("OK ") >= 4
    assert_hidden(text, keys)


def test_a_key_replaced_in_env_during_the_check_is_still_masked(monkeypatch, capsys, keys):
    everything = " ".join(keys.values())

    def reply(request, kw):
        ck.ENV.write_text("")
        return httpx.Response(403, text=everything, request=request)

    answers(monkeypatch, reply)
    assert_hidden(shown(capsys), keys)
