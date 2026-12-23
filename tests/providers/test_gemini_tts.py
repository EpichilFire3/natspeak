"""Gemini speech generation, and the vendors' newer models and languages. No network."""

import base64
import json

import numpy as np
import pytest
import respx

from voice_ai.cache.store import CacheStore, cached_synth
from voice_ai.config import get_settings
from voice_ai.contracts import SynthRequest
from voice_ai.cost.guard import CostGuard, estimate_inr
from voice_ai.providers import elevenlabs, sarvam
from voice_ai.providers.gemini_tts import URL
from voice_ai.providers.registry import get_provider

from .conftest import KEY

TEXT = "आपका कोड <short pause> 4 7 है।"
# What Google really answered to an invalid key on 2026-12-24: an array, and 400, not the documented 401.
WRONG_KEY = [{"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                        "status": "INVALID_ARGUMENT",
                        "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo",
                                     "reason": "API_KEY_INVALID", "domain": "googleapis.com"}]}}]


@pytest.fixture(autouse=True)
def gemini_key(request, monkeypatch, offline_settings):
    if not request.node.get_closest_marker("live"):
        monkeypatch.setenv("GEMINI_API_KEY", KEY)


def req(provider="gemini", model="gemini-3.8-flash-tts", text=TEXT, **kw):
    return SynthRequest(provider=provider, model=model, text=text, **kw)


def answer(data, mime="audio/wav", **kw):
    audio = {"type": "audio", "mime_type": mime, "data": base64.b64encode(data).decode()}
    return {"id": "v1_a", "object": "interaction", "status": "completed",
            "steps": [{"type": "model_output", "content": [audio]}],
            "usage": {"total_input_tokens": 12, "total_output_tokens": 50}, **kw}


@respx.mock
def test_request_and_audio(tmp_path, wav_bytes):
    route = respx.post(URL).respond(json=answer(wav_bytes))
    r = get_provider("gemini", out_dir=tmp_path).synth(
        req(language="gu-IN", voice="Iapetus", params={"style": "speaking slowly", "seed": 3})
    )
    assert r.status == "ok" and r.sample_rate == 24_000 and r.duration_s == pytest.approx(0.1)
    assert r.provider_timing is None
    assert json.loads(route.calls.last.request.content) == {
        "model": "gemini-3.8-flash-tts", "store": False, "seed": 3,
        "input": [{"type": "user_input", "content": [{
            "type": "text", "text": TEXT,
            "annotations": [{"type": "speech_metadata", "style": "speaking slowly"}]}]}],
        "response_format": {"type": "audio", "mime_type": "audio/wav", "sample_rate": 24_000},
        "generation_config": {"speech_config": [{"voice": "Iapetus", "language": "gu-IN"}]},
    }
    assert route.calls.last.request.headers["x-goog-api-key"] == KEY


@respx.mock
def test_plain_request_has_no_style(tmp_path, wav_bytes):
    route = respx.post(URL).respond(json=answer(wav_bytes))
    get_provider("gemini", out_dir=tmp_path).synth(req(params={"text_normalization": "disabled"}))
    body = json.loads(route.calls.last.request.content)
    assert "annotations" not in body["input"][0]["content"][0]
    assert body["generation_config"]["speech_config"] == {
        "voice": "Kore", "language": "hi-IN", "text_normalization": "disabled"}


@respx.mock
def test_raw_pcm(tmp_path):
    pcm = np.zeros(800, "<i2").tobytes()
    respx.post(URL).respond(json=answer(pcm, "audio/l16"))
    r = get_provider("gemini", out_dir=tmp_path).synth(req(output_format="pcm", params={"sample_rate": 8000}))
    assert r.sample_rate == 8000 and r.duration_s == pytest.approx(0.1)


@respx.mock
def test_a_wrong_key_is_not_cached_as_a_refused_request(tmp_path):
    respx.post(URL).respond(400, json=WRONG_KEY)
    store = CacheStore(tmp_path / "c", "record")
    r = cached_synth(get_provider("gemini", out_dir=tmp_path), req(), store)
    assert (r.status, r.error_code) == ("rejected", 401) and "API key not valid" in r.error_detail
    assert not list((tmp_path / "c").glob("gemini/*"))
    assert CostGuard(tmp_path / "c/ledger.jsonl").totals()[0] == 0


@respx.mock
def test_a_refused_request_is_cached(tmp_path):
    message = "The value 'Nobody' is not supported for 'voice'."
    body = {"error": {"code": "invalid_request", "message": message}}
    route = respx.post(URL).respond(400, json=body)
    store = CacheStore(tmp_path / "c", "record")
    for _ in range(2):
        r = cached_synth(get_provider("gemini", out_dir=tmp_path), req(voice="Nobody"), store)
        assert (r.status, r.error_code) == ("rejected", 400) and "Nobody" in r.error_detail
    assert route.call_count == 1


@respx.mock
@pytest.mark.parametrize(
    "body", [{}, answer(b"junk"), answer(b"", status="failed", error={"code": "safety"}),
             {"status": "completed", "steps": [{"type": "model_output", "content": []}]}],
)
def test_unreadable_answers_are_errors(tmp_path, body):
    respx.post(URL).respond(json=body)
    r = get_provider("gemini", out_dir=tmp_path).synth(req())
    assert r.status == "error" and "could not read the answer" in r.error_detail


@respx.mock
def test_an_unreadable_answer_is_never_paid_for_twice(tmp_path, monkeypatch, wav_bytes):
    """Gemini sometimes answers a speech request with text and no audio."""
    monkeypatch.setenv("KIT_CACHE_MODE", "record")
    route = respx.post(URL).respond(json={"status": "completed", "steps": [
        {"type": "model_output", "content": [{"type": "text", "text": "नमस्ते"}]}]})
    store = CacheStore(mode="record")

    def ask():  # a new output folder each time, as in a new process
        out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
        return cached_synth(get_provider("gemini", out_dir=out), req(), store)

    first = ask()
    assert (first.status, first.error_code) == ("error", 200) and "no audio" in first.error_detail
    spent = CostGuard(store.root / "ledger.jsonl").totals()[0]
    assert spent > 0
    again = ask()
    assert again.status == "error" and "already paid for" in again.error_detail
    assert "no audio" in again.error_detail and again.raw_response_path.exists()
    assert route.call_count == 1 and CostGuard(store.root / "ledger.jsonl").totals()[0] == spent

    # Once the reader understands the answer, the same file gives the audio.
    again.raw_response_path.write_text(json.dumps(answer(wav_bytes)), "utf-8")
    assert ask().status == "ok" and ask().status == "ok" and route.call_count == 1
    assert not list(store.root.glob("gemini/*unreadable*"))


@respx.mock
def test_live_mode_calls_again_after_an_unreadable_answer(tmp_path, monkeypatch, wav_bytes):
    monkeypatch.setenv("KIT_CACHE_MODE", "live")
    route = respx.post(URL).respond(json={})
    assert get_provider("gemini", out_dir=tmp_path).synth(req()).status == "error"
    route.respond(json=answer(wav_bytes))
    assert get_provider("gemini", out_dir=tmp_path).synth(req()).status == "ok" and route.call_count == 2


@respx.mock
@pytest.mark.parametrize("body", [
    {"error": {"code": "failed_precondition", "message": "Enable billing for this project."}},
    [{"error": {"code": 400, "message": "Enable billing.", "status": "FAILED_PRECONDITION"}}],
])
def test_an_account_problem_is_not_cached_as_a_refused_request(tmp_path, wav_bytes, body):
    route = respx.post(URL).respond(400, json=body)
    store = CacheStore(tmp_path / "c", "record")
    r = cached_synth(get_provider("gemini", out_dir=tmp_path), req(), store)
    assert r.status != "ok" and r.error_code == 402 and "billing" in r.error_detail
    assert not list((tmp_path / "c").glob("gemini/*"))
    assert CostGuard(tmp_path / "c/ledger.jsonl").totals()[0] == 0
    route.respond(json=answer(wav_bytes))  # billing is enabled
    assert cached_synth(get_provider("gemini", out_dir=tmp_path), req(), store).status == "ok"


@respx.mock
def test_an_echoed_key_is_redacted(tmp_path):
    respx.post(URL).respond(403, json={"error": {"code": "permission_denied", "message": f"bad key {KEY}"}})
    r = get_provider("gemini", out_dir=tmp_path).synth(req())
    assert r.error_code == 403 and "bad key" in r.error_detail and KEY not in r.error_detail


@respx.mock
def test_mp3_is_not_sent(tmp_path):
    route = respx.post(URL)
    r = get_provider("gemini", out_dir=tmp_path).synth(req(output_format="mp3"))
    assert r.status == "error" and "not sent" in r.error_detail and route.call_count == 0


def test_digits_cost_more_than_letters():
    p = get_provider("gemini")
    assert p.estimate_cost(req(text="7" * 10)) == pytest.approx(6 * p.estimate_cost(req(text="क" * 10)))


@respx.mock
@pytest.mark.parametrize(("language", "code"), [("gu-IN", "gu"), ("en-IN", "en"), ("mr-IN", "mr")])
@pytest.mark.parametrize("model", ["eleven_v4", "eleven_v4_turbo"])
def test_elevenlabs_v4_has_the_same_request_shape(tmp_path, wav_bytes, model, language, code):
    assert model in elevenlabs.ElevenLabsProvider.models
    route = respx.post(url__startswith=elevenlabs.URL.format(voice="v1")).respond(
        json={"audio_base64": base64.b64encode(wav_bytes).decode(), "alignment": None})
    r = get_provider("elevenlabs", out_dir=tmp_path).synth(
        req("elevenlabs", model, voice="v1", language=language, params={"previous_text": "नमस्ते।"}))
    assert r.status == "ok"
    assert json.loads(route.calls.last.request.content) == {
        "text": TEXT, "model_id": model, "language_code": code, "previous_text": "नमस्ते।"}


@respx.mock
@pytest.mark.parametrize("language", ["gu-IN", "en-IN"])
def test_sarvam_takes_gujarati_and_english(tmp_path, wav_bytes, language):
    route = respx.post(sarvam.URL).respond(json={"audios": [base64.b64encode(wav_bytes).decode()]})
    r = get_provider("sarvam", out_dir=tmp_path).synth(req("sarvam", "bulbul:v4-flash", language=language))
    assert r.status == "ok" and json.loads(route.calls.last.request.content)["language_code"] == language


def test_v4_turbo_is_half_the_price():
    assert estimate_inr("elevenlabs", "eleven_v4_turbo", 100) == pytest.approx(
        estimate_inr("elevenlabs", "eleven_v4", 100) / 2)


@pytest.mark.live
@pytest.mark.parametrize("model", ["gemini-3.8-flash-lite-tts"])
def test_live_synth(tmp_path, model):
    settings = get_settings()
    if settings.kit_cache_mode != "live" or not settings.gemini_api_key:
        pytest.skip("needs KIT_CACHE_MODE=live and GEMINI_API_KEY")
    r = get_provider("gemini", out_dir=tmp_path).synth(req(model=model, text="नमस्ते।"))
    assert r.status == "ok", r.error_detail
    assert r.duration_s > 0.3
