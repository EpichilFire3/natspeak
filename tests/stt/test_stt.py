"""Speech-to-text adapters against answers shaped like the documented schemas (docs/vendors/). No network."""

import base64
import hashlib
import io
import json
import re

import httpx
import numpy as np
import pytest
import respx
import soundfile as sf

from natspeak.cache.store import CacheDamaged, CacheMiss, CacheStore
from natspeak.config import get_settings
from natspeak.cost.guard import CostGuard, OverBudget, load_prices
from natspeak.providers._http import MissingKey, VendorError
from natspeak.providers.sarvam_stt import URL as SARVAM_URL
from natspeak.stt import Transcriber, Transcript, Word, available, get_transcriber
from natspeak.stt.gemini import URL as GEMINI_URL
from natspeak.stt.groq import URL as GROQ_URL

from .conftest import KEY

TEXT = "आपका कोड 4 है।"
WORDS = [("आपका", 0.1, 0.5), ("कोड", 0.6, 0.9), ("4", 1.0, 1.3), ("है।", 1.4, 1.6)]

SARVAM = {"request_id": "r1", "transcript": TEXT, "language_code": "hi-IN",
          "words": [{"text": t, "start": s, "end": e} for t, s, e in WORDS]}
GROQ = {"task": "transcribe", "language": "Hindi", "duration": 2.0, "text": f" {TEXT}",
        "words": [{"word": f" {t}", "start": s, "end": e} for t, s, e in WORDS],
        "segments": [], "x_groq": {"id": "req_1"}}


def interaction(content, **kw):
    return {"id": "v1_a", "object": "interaction", "status": "completed", "model": "m",
            "steps": [{"type": "thought", "signature": "s"}, {"type": "model_output", "content": content}],
            "usage": {"total_input_tokens": 60, "total_output_tokens": 40, "total_thought_tokens": 0}, **kw}


GEMINI = interaction([{"type": "text", "text": TEXT, "annotations": [
    {"type": "word_info", "text": t, "language_code": "hi", "start_offset": f"{s:.3f}s",
     "end_offset": f"{e:.3f}s"} for t, s, e in WORDS]}])

VENDORS = {"sarvam": (SARVAM_URL, SARVAM), "groq": (GROQ_URL, GROQ), "gemini": (GEMINI_URL, GEMINI)}
NAMES = sorted(VENDORS)

# What each service really answered to an invalid key on 2026-12-24.
WRONG_KEY = {
    "sarvam": (403, {"error": {"message": "Invalid or missing authentication credentials",
                               "code": "invalid_api_key_error", "request_id": "r"}}),
    "groq": (401, {"error": {"message": "Invalid API Key", "type": "invalid_request_error",
                             "code": "invalid_api_key"}}),
    "gemini": (400, [{"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                                "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}}]),
}


def form(route):
    """The text fields of the last multipart request, and the audio it carried."""
    request = route.calls.last.request
    boundary = re.search("boundary=(.+)", request.headers["content-type"])[1].encode()
    fields, audio = {}, None  # a repeated field is joined with commas
    for part in request.content.split(b"--" + boundary)[1:-1]:
        head, body = part.strip(b"\r\n").split(b"\r\n\r\n", 1)
        name = re.search(rb'name="([^"]+)"', head)[1].decode()
        if name == "file":
            audio = body
        else:
            fields[name] = ",".join(filter(None, [fields.get(name), body.decode()]))
    return fields, audio


def ledger(tmp_path):
    return [json.loads(x) for x in (tmp_path / "cache/ledger.jsonl").read_text().splitlines()]


# --- Requests and answers ---------------------------------------------------------------------------------


@respx.mock
@pytest.mark.parametrize("name", NAMES)
def test_transcript(clip, name):
    url, answer = VENDORS[name]
    respx.post(url).respond(json=answer)
    stt = get_transcriber(name)
    assert isinstance(stt, Transcriber)
    t = stt.transcribe(clip, "hi-IN")
    assert (t.text, t.language, t.provider, t.model) == (TEXT, "hi-IN", name, stt.models[0])
    assert [(w.text, w.start, w.end) for w in t.words] == WORDS
    assert t.cost_inr > 0 and t.latency_ms > 0
    assert json.loads(t.raw_response_path.read_text("utf-8")) == answer


@respx.mock
def test_sarvam_request(clip):
    route = respx.post(SARVAM_URL).respond(json=SARVAM)
    get_transcriber("sarvam").transcribe(clip, "gu-IN", mode="transcribe", keyterms=["कमल नगर"])
    fields, audio = form(route)
    assert fields == {"model": "saaras:v4", "mode": "transcribe", "language_code": "gu-IN",
                      "timestamp_granularity": "word", "keyterms": '["कमल नगर"]'}
    assert route.calls.last.request.headers["api-subscription-key"] == KEY
    info = sf.info(io.BytesIO(audio))
    assert (info.subtype, info.samplerate, info.channels) == ("PCM_16", 16_000, 1)


@respx.mock
def test_sarvam_word_without_times_stays_in_the_text(clip):
    words = [{"text": "आपका", "start": None, "end": None}, {"text": "कोड", "start": 0.6, "end": 0.9}]
    respx.post(SARVAM_URL).respond(json=SARVAM | {"words": words})
    t = get_transcriber("sarvam").transcribe(clip, "hi-IN")
    assert t.words == [Word(text="कोड", start=0.6, end=0.9)] and t.text == TEXT


@respx.mock
@pytest.mark.parametrize(
    ("language", "code"), [("hi-IN", "hi"), ("mr-IN", "mr"), ("gu-IN", "gu"), ("en-IN", "en")]
)
def test_groq_request(clip, language, code):
    route = respx.post(GROQ_URL).respond(json=GROQ)
    get_transcriber("groq").transcribe(clip, language, model="whisper-large-v3-turbo")
    fields, _ = form(route)
    assert fields == {"model": "whisper-large-v3-turbo", "language": code, "response_format": "verbose_json",
                      "timestamp_granularities[]": "word,segment", "temperature": "0"}
    assert route.calls.last.request.headers["authorization"] == f"Bearer {KEY}"


@respx.mock
def test_gemini_transcribe_request(clip):
    route = respx.post(GEMINI_URL).respond(json=GEMINI)
    get_transcriber("gemini").transcribe(clip, "mr-IN", custom_vocabulary=["कमल"])
    body = json.loads(route.calls.last.request.content)
    audio = base64.b64decode(body["input"][0].pop("data"))
    assert sf.info(io.BytesIO(audio)).subtype == "PCM_16"
    assert body == {
        "model": "gemini-transcribe-1", "store": False,
        "input": [{"type": "audio", "mime_type": "audio/wav"}],
        "generation_config": {"transcription_config": {
            "language_codes": ["mr-IN"], "custom_vocabulary": ["कमल"],
            "mode": {"type": "verbatim", "timestamp_granularities": ["word"]}}},
    }
    assert route.calls.last.request.headers["x-goog-api-key"] == KEY


@respx.mock
def test_gemini_general_model_answers_in_json(clip):
    answer = interaction([{"type": "text", "text": json.dumps({"transcript": TEXT})}])
    route = respx.post(GEMINI_URL).respond(json=answer)
    stt = get_transcriber("gemini")
    t = stt.transcribe(clip, "gu-IN", model="gemini-3.5-flash-lite", thinking_level="low")
    assert t.text == TEXT and t.words == []
    body = json.loads(route.calls.last.request.content)
    assert "Gujarati" in body["input"][0]["text"] and body["generation_config"] == {"thinking_level": "low"}
    assert body["response_format"]["schema"]["required"] == ["transcript"]
    p = load_prices()
    expected = (60 * 0.3 + 40 * 2.5) / 1e6 * p["usd_inr"]["rate"]
    assert t.cost_inr == pytest.approx(expected)


@respx.mock
@pytest.mark.parametrize(
    "text", ["not json", '{"transcript": 5}', '{"text": "x"}', '{"transcript": "x", "n": 1}']
)
def test_gemini_json_is_checked_strictly(clip, text):
    respx.post(GEMINI_URL).respond(json=interaction([{"type": "text", "text": text}]))
    with pytest.raises(VendorError, match="could not read"):
        get_transcriber("gemini").transcribe(clip, "hi-IN", model="gemini-3.5-flash-lite")


@respx.mock
@pytest.mark.parametrize("wrap", [
    "```json\n{}\n```", "```\n{}\n```", "Here is the transcript: {}", "Set {{x}}:\n{}\nAnything else?",
    "\n{}\n",
])
def test_gemini_json_in_a_fence_or_a_sentence(clip, wrap):
    text = wrap.format(json.dumps({"transcript": f"{TEXT} {{4}}"}, ensure_ascii=False))
    respx.post(GEMINI_URL).respond(json=interaction([{"type": "text", "text": text}]))
    t = get_transcriber("gemini").transcribe(clip, "hi-IN", model="gemini-3.5-flash-lite")
    assert t.text == f"{TEXT} {{4}}"


@respx.mock
def test_gemini_two_answers_are_not_one(clip):
    text = '{"transcript": "4"} or {"transcript": "5"}'
    respx.post(GEMINI_URL).respond(json=interaction([{"type": "text", "text": text}]))
    with pytest.raises(VendorError, match="found 2"):
        get_transcriber("gemini").transcribe(clip, "hi-IN", model="gemini-3.5-flash-lite")


# --- Failures ---------------------------------------------------------------------------------------------


@respx.mock
@pytest.mark.parametrize("name", NAMES)
def test_wrong_key(clip, tmp_path, name):
    code, body = WRONG_KEY[name]
    route = respx.post(VENDORS[name][0]).respond(code, json=body)
    with pytest.raises(VendorError) as e:
        get_transcriber(name).transcribe(clip, "hi-IN")
    assert e.value.code == (401 if name == "gemini" else code)
    assert route.call_count == 1
    assert ledger(tmp_path)[-1]["status"] == "rejected" and ledger(tmp_path)[-1]["cost_inr"] == 0


@respx.mock
@pytest.mark.parametrize("body", [
    {"error": {"code": "failed_precondition", "message": "Enable billing for this project."}},
    [{"error": {"code": 400, "message": "Enable billing.", "status": "FAILED_PRECONDITION"}}],
])
def test_gemini_account_problem_is_not_reported_as_a_bad_request(clip, body):
    respx.post(GEMINI_URL).respond(400, json=body)
    with pytest.raises(VendorError, match="billing") as e:
        get_transcriber("gemini").transcribe(clip, "hi-IN")
    assert e.value.code == 402


@respx.mock
@pytest.mark.parametrize("name", NAMES)
def test_an_echoed_key_reaches_neither_the_error_nor_the_disk(clip, tmp_path, name):
    route = respx.post(VENDORS[name][0]).respond(403, json={"error": {"message": f"bad key {KEY}"}})
    with pytest.raises(VendorError) as e:
        get_transcriber(name).transcribe(clip, "hi-IN")
    assert "bad key" in str(e.value) and KEY not in str(e.value)
    route.mock(side_effect=httpx.ConnectError(f"failed with {KEY}"))
    with pytest.raises(VendorError) as e:
        get_transcriber(name).transcribe(clip, "hi-IN")
    assert KEY not in str(e.value)
    route.mock(side_effect=None)
    route.respond(json={"unexpected": KEY})
    with pytest.raises(VendorError) as e:
        get_transcriber(name).transcribe(clip, "hi-IN")
    assert KEY not in str(e.value)
    assert not any(KEY in p.read_text("utf-8") for p in (tmp_path / "cache").rglob("*") if p.is_file())


@respx.mock
@pytest.mark.parametrize("name", NAMES)
def test_missing_key_costs_nothing(clip, tmp_path, monkeypatch, name):
    monkeypatch.delenv(f"{name.upper()}_API_KEY")
    with pytest.raises(MissingKey, match=f"{name.upper()}_API_KEY"):
        get_transcriber(name).transcribe(clip, "hi-IN")
    assert ledger(tmp_path)[-1]["status"] == "not sent" and ledger(tmp_path)[-1]["cost_inr"] == 0


@respx.mock
@pytest.mark.parametrize("name", NAMES)
def test_an_unreadable_answer_is_charged_and_kept(clip, tmp_path, name):
    respx.post(VENDORS[name][0]).respond(json={"unexpected": True})
    with pytest.raises(VendorError, match="could not read the answer") as e:
        get_transcriber(name).transcribe(clip, "hi-IN")
    assert e.value.code == 200
    assert ledger(tmp_path)[-1]["status"] == "ok" and ledger(tmp_path)[-1]["cost_inr"] > 0
    [kept] = (tmp_path / f"cache/{name}_stt").glob("*.unreadable.json")
    assert json.loads(kept.read_text()) == {"unexpected": True}


@respx.mock
@pytest.mark.parametrize("name", NAMES)
def test_an_unreadable_answer_is_never_paid_for_twice(clip, tmp_path, monkeypatch, name):
    url, answer = VENDORS[name]
    route = respx.post(url).respond(json={"unexpected": True})
    stt = get_transcriber(name)
    for mode in ("record", "record", "replay"):
        monkeypatch.setenv("KIT_CACHE_MODE", mode)
        with pytest.raises(VendorError, match="could not read the answer"):
            stt.transcribe(clip, "hi-IN")
    assert route.call_count == 1 and len(ledger(tmp_path)) == 2  # reserved, settled

    # A reader that has learned the shape gets the transcript, at the price of the original call.
    paid = ledger(tmp_path)[-1]["cost_inr"]
    with monkeypatch.context() as m:
        m.setattr(type(stt), "_read", lambda self, body, model: ("हाँ", []))
        t = stt.transcribe(clip, "hi-IN")
    assert t.text == "हाँ" and t.cost_inr == pytest.approx(paid, abs=1e-6) and t.latency_ms > 0
    assert stt.transcribe(clip, "hi-IN") == t and route.call_count == 1
    assert not list((tmp_path / f"cache/{name}_stt").glob("*unreadable*"))

    monkeypatch.setenv("KIT_CACHE_MODE", "live")
    route.respond(json=answer)
    assert stt.transcribe(clip, "hi-IN").text == TEXT and route.call_count == 2


@respx.mock
@pytest.mark.parametrize(
    ("name", "answer"),
    [("sarvam", SARVAM | {"transcript": None}), ("groq", GROQ | {"text": None}),
     ("gemini", interaction([{"type": "text", "text": None}])), ("gemini", interaction([]))],
)
def test_a_null_transcript_is_a_vendor_error_and_is_kept(clip, tmp_path, name, answer):
    respx.post(VENDORS[name][0]).respond(json=answer)
    with pytest.raises(VendorError, match="could not read the answer") as e:
        get_transcriber(name).transcribe(clip, "hi-IN")
    assert e.value.code == 200
    [kept] = (tmp_path / f"cache/{name}_stt").glob("*.unreadable.json")
    assert json.loads(kept.read_text("utf-8")) == answer


@respx.mock
def test_server_errors_are_retried_then_charged(clip, tmp_path):
    waits = []
    route = respx.post(GROQ_URL).respond(503, json={"error": {"message": "busy", "type": "x"}})
    with pytest.raises(VendorError, match="busy"):
        get_transcriber("groq", sleep=waits.append).transcribe(clip, "hi-IN")
    assert route.call_count == 2 and waits == [1.0]
    assert ledger(tmp_path)[-1]["cost_inr"] > 0


@respx.mock
def test_gemini_must_have_finished(clip):
    respx.post(GEMINI_URL).respond(json=GEMINI | {"status": "incomplete"})
    with pytest.raises(VendorError, match="incomplete"):
        get_transcriber("gemini").transcribe(clip, "hi-IN")


@respx.mock
@pytest.mark.parametrize(
    ("name", "kw", "message"),
    [("groq", {"language": "ta-IN"}, "unknown language"),
     ("groq", {"mode": "verbatim"}, "does not take mode"),
     ("gemini", {"thinking_level": "low"}, "does not take thinking_level"),
     ("gemini", {"model": "gemini-3.5-flash-lite", "custom_vocabulary": ["x"]}, "does not take custom_voc")],
)
def test_bad_requests_are_not_sent(clip, name, kw, message):
    route = respx.post()
    with pytest.raises(ValueError, match=message):
        get_transcriber(name).transcribe(clip, **{"language": "hi-IN", **kw})
    assert route.call_count == 0


@respx.mock
def test_sarvam_refuses_long_clips_before_paying(tmp_path):
    long = tmp_path / "long.wav"
    sf.write(long, np.zeros(31 * 8000), 8000)
    with pytest.raises(ValueError, match="30"):
        get_transcriber("sarvam").transcribe(long, "hi-IN")
    assert not (tmp_path / "cache").exists()


# --- Cache and spend caps ---------------------------------------------------------------------------------


@respx.mock
@pytest.mark.parametrize("name", NAMES)
def test_cache_modes(clip, tmp_path, monkeypatch, name):
    url, answer = VENDORS[name]
    route = respx.post(url).respond(json=answer)
    stt = get_transcriber(name)
    monkeypatch.setenv("KIT_CACHE_MODE", "replay")
    with pytest.raises(CacheMiss):
        stt.transcribe(clip, "hi-IN")
    monkeypatch.setenv("KIT_CACHE_MODE", "record")
    first = stt.transcribe(clip, "hi-IN")
    assert stt.transcribe(clip, "hi-IN") == first and route.call_count == 1
    monkeypatch.setenv("KIT_CACHE_MODE", "replay")
    assert stt.transcribe(clip, "hi-IN") == first and route.call_count == 1
    monkeypatch.setenv("KIT_CACHE_MODE", "live")
    stt.transcribe(clip, "hi-IN")
    assert route.call_count == 2
    leftovers = [p.name for p in (tmp_path / f"cache/{name}_stt").iterdir() if p.name.startswith(".")]
    assert leftovers == []


@respx.mock
def test_cache_key_covers_audio_language_model_and_params(clip, tmp_path):
    route = respx.post(SARVAM_URL).respond(json=SARVAM)
    stt = get_transcriber("sarvam")
    other = tmp_path / "other.wav"
    sf.write(other, np.zeros(8000), 16_000)
    stt.transcribe(clip, "hi-IN")
    stt.transcribe(clip, "mr-IN")
    stt.transcribe(clip, "hi-IN", mode="transcribe")
    stt.transcribe(other, "hi-IN")
    assert route.call_count == 4
    renamed = tmp_path / "renamed.wav"
    renamed.write_bytes(clip.read_bytes())
    stt.transcribe(renamed, "hi-IN")
    assert route.call_count == 4


@respx.mock
@pytest.mark.parametrize(
    ("name", "default", "other"),
    [("sarvam", {"mode": "verbatim"}, {"mode": "translit"}),
     ("groq", {"temperature": 0.0}, {"temperature": 0.2})],
)
def test_a_default_left_out_or_spelled_out_is_paid_once(clip, name, default, other):
    url, answer = VENDORS[name]
    route = respx.post(url).respond(json=answer)
    stt = get_transcriber(name)
    first = stt.transcribe(clip, "hi-IN")
    assert stt.transcribe(clip, "hi-IN", **default) == first
    assert stt.transcribe(clip, "hi-IN", **dict.fromkeys(default)) == first
    assert route.call_count == 1
    stt.transcribe(clip, "hi-IN", **other)
    assert route.call_count == 2


@respx.mock
def test_entries_made_before_defaults_were_in_the_key_still_count(clip, tmp_path):
    """The key as it was then: no `temperature` in the parameters."""
    route = respx.post(GROQ_URL).respond(json=GROQ)
    first = get_transcriber("groq").transcribe(clip, "hi-IN")
    folder = first.raw_response_path.parent
    request = json.loads((folder / "request.json").read_text("utf-8"))
    assert request["params"] == {"temperature": 0}
    text = json.dumps(request | {"params": {}}, sort_keys=True, ensure_ascii=False)
    folder.rename(folder.with_name(hashlib.sha256(text.encode()).hexdigest()))
    assert get_transcriber("groq").transcribe(clip, "hi-IN").text == first.text
    assert get_transcriber("groq").transcribe(clip, "hi-IN", temperature=0).text == first.text
    assert route.call_count == 1


@respx.mock
def test_damaged_entry_is_reported(clip):
    respx.post(GROQ_URL).respond(json=GROQ)
    t = get_transcriber("groq").transcribe(clip, "hi-IN")
    (t.raw_response_path.parent / "response.json").write_text("{")
    with pytest.raises(CacheDamaged):
        get_transcriber("groq").transcribe(clip, "hi-IN")


@respx.mock
def test_spend_cap_is_shared_with_synthesis(clip, tmp_path):
    route = respx.post(GROQ_URL).respond(json=GROQ)
    guard = CostGuard(tmp_path / "ledger.jsonl", max_spend_inr=1.0)
    guard.record("sarvam", "bulbul:v3", 10, 0.99)
    stt = get_transcriber("groq", guard=guard, store=CacheStore(tmp_path / "c", "record"))
    with pytest.raises(OverBudget):
        stt.transcribe(clip, "hi-IN")
    assert route.call_count == 0


@respx.mock
def test_the_settled_cost_is_the_transcripts_cost(clip, tmp_path):
    respx.post(GEMINI_URL).respond(json=GEMINI)
    t = get_transcriber("gemini").transcribe(clip, "hi-IN")
    assert t.cost_inr == pytest.approx((60 * 1.25 + 40 * 7.5) / 1e6 * load_prices()["usd_inr"]["rate"])
    reserved, settled = ledger(tmp_path)
    assert (reserved["status"], settled["status"]) == ("reserved", "ok") and reserved["id"] == settled["id"]
    assert settled["cost_inr"] == pytest.approx(t.cost_inr, abs=1e-6)
    assert settled["provider"] == "gemini_stt"


def test_estimates():
    rate = load_prices()["usd_inr"]["rate"]
    assert get_transcriber("sarvam").estimate_cost(60) == pytest.approx(0.49)
    groq = get_transcriber("groq")
    assert groq.estimate_cost(3) == groq.estimate_cost(10) == pytest.approx(0.111 * rate / 360)
    assert groq.estimate_cost(3600, "whisper-large-v3-turbo") == pytest.approx(0.04 * rate)
    assert get_transcriber("gemini").estimate_cost(1) == pytest.approx((25 * 1.25 + 10 * 7.5) / 1e6 * rate)


# --- Mock and registry ------------------------------------------------------------------------------------


def test_mock_scripts(tmp_path):
    full = Transcript(text="पूरा", language="hi-IN", provider="x", model="y")
    assert get_transcriber("mock", script="हाँ").transcribe("a.wav", "hi-IN").text == "हाँ"
    listed = get_transcriber("mock", script=["एक", full])
    assert listed.transcribe("a.wav", "hi-IN").text == "एक"
    assert listed.transcribe("b.wav", "hi-IN", mode="m") is full
    assert listed.calls[1] == (listed.calls[1][0], "hi-IN", {"mode": "m"})
    with pytest.raises(LookupError, match="only 2"):
        listed.transcribe("c.wav", "hi-IN")
    named = get_transcriber("mock", script={"a": "अ", "b.wav": "ब"})
    assert [named.transcribe(tmp_path / f, "hi-IN").text for f in ("a.wav", "b.wav")] == ["अ", "ब"]
    with pytest.raises(LookupError, match="c.wav"):
        named.transcribe("c.wav", "hi-IN")
    by_call = get_transcriber("mock", script=lambda path, language: f"{path.stem} {language}")
    assert by_call.transcribe("d.wav", "gu-IN").text == "d gu-IN"
    assert isinstance(by_call, Transcriber) and by_call.estimate_cost(5) == 0


def test_registry():
    assert available() == ["gemini", "groq", "mock", "sarvam"]
    with pytest.raises(ValueError, match="choose from"):
        get_transcriber("nobody")


# --- Live -------------------------------------------------------------------------------------------------


@pytest.mark.live
@pytest.mark.parametrize(("name", "model"), [("sarvam", None), ("groq", None), ("gemini", None),
                                             ("gemini", "gemini-3.5-flash-lite")])
def test_live_transcribe(name, model):
    settings = get_settings()
    if settings.kit_cache_mode == "replay" or not getattr(settings, f"{name}_api_key"):
        pytest.skip(f"needs KIT_CACHE_MODE=record or live and {name.upper()}_API_KEY")
    from natspeak.providers.mock import FIXTURES

    t = get_transcriber(name).transcribe(FIXTURES / "hindi_question.wav", "hi-IN", model=model)
    assert t.provider == name  # the fixture is synthetic, so what is heard in it is not checked
